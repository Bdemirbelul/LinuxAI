"""Syntax and safety checks for dataset commands.

These checks parse and classify shell text. They never execute it.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass, field

from linuxai.data_v2.options import UtilityOptions, load_option_tables
from linuxai.validate import (
    BANNED_CHMOD_PREFIXES,
    BANNED_REDIRECT_PREFIXES,
    FIND_BANNED,
    validate_command,
)

DESTRUCTIVE = frozenset(
    {
        "rm",
        "rmdir",
        "shred",
        "unlink",
        "dd",
        "mkfs",
        "wipefs",
        "fdisk",
        "parted",
        "shutdown",
        "reboot",
        "halt",
        "poweroff",
        "init",
        "telinit",
        "sudo",
        "su",
        "doas",
        "pkexec",
        "kill",
        "killall",
        "pkill",
        "skill",
        "userdel",
        "groupdel",
        "useradd",
        "groupadd",
        "passwd",
        "chpasswd",
        "chown",
        "chgrp",
        "iptables",
        "nft",
        "systemctl",
        "mkswap",
        "swapon",
        "swapoff",
    }
)
SHELLS = frozenset({"sh", "bash", "dash", "zsh", "ksh", "eval", "source", "exec"})
IN_PLACE = frozenset({"-i", "--in-place"})
WRITE_REDIRECTS = frozenset({">", ">>", "2>", "2>>", "&>", "&>>"})
MAX_COMMAND_CHARS = 2000

_TABLES: dict[str, UtilityOptions] | None = None


@dataclass
class Assessment:
    ok: bool
    reason: str
    tools: list[str] = field(default_factory=list)
    composition: str = ""
    argument_check: str = ""


def option_tables() -> dict[str, UtilityOptions]:
    global _TABLES
    if _TABLES is None:
        _TABLES = load_option_tables()
    return _TABLES


def normalize_instruction(text: str) -> str:
    return " ".join(text.split())


def normalize_command(command: str) -> str:
    stripped = command.strip()
    collapsed = _collapse_ws(stripped)
    try:
        if shlex.split(stripped, posix=True) == shlex.split(collapsed, posix=True):
            return collapsed
    except ValueError:
        return stripped
    return stripped


def assess(command: str) -> Assessment:
    if not isinstance(command, str) or not command.strip():
        return Assessment(False, "empty")
    if command != command.strip():
        return Assessment(False, "surrounding whitespace")
    if "\n" in command or "\r" in command or "\x00" in command:
        return Assessment(False, "command is not a single line")
    if len(command) > MAX_COMMAND_CHARS:
        return Assessment(False, "too long")
    ok, _reason = validate_command(command)
    if ok:
        tools, composition = _describe_simple(command)
        return Assessment(True, "ok", tools, composition, "closed_grammar")
    try:
        return _assess_broader(command, depth=0)
    except ValueError as exc:
        return Assessment(False, str(exc))


def consistent_instruction(instruction: str, command: str) -> tuple[bool, str]:
    """Check a head/tail count when both sides expose one. Otherwise keep the pair."""
    tools = _utility_names(command)
    if not tools or tools[0] not in {"head", "tail"}:
        return True, "not_verifiable"
    count = _head_tail_count(command)
    if count is None:
        return True, "not_verifiable"
    numbers = _integers(instruction)
    if not numbers:
        return True, "not_verifiable"
    if count not in numbers:
        return False, f"instruction counts {sorted(numbers)} disagree with {tools[0]} count {count}"
    return True, "head_tail_count"


def _assess_broader(command: str, depth: int) -> Assessment:
    if depth > 3:
        return Assessment(False, "substitution nested too deeply")
    rewritten, inners = _extract_substitutions(command)
    for inner in inners:
        inner_result = assess(inner) if depth == 0 else _assess_broader(inner, depth + 1)
        if not inner_result.ok:
            return Assessment(False, f"inner command: {inner_result.reason}")
    stages, separators = _split_stages(rewritten)
    if not stages:
        return Assessment(False, "empty")
    tools: list[str] = []
    saw_redirect = False
    for stage in stages:
        try:
            tokens = shlex.split(stage, posix=True)
        except ValueError as exc:
            return Assessment(False, f"quoting: {exc}")
        argv, redirects, error = _parse_stage(tokens)
        if error:
            return Assessment(False, error)
        if any(token.startswith("__SUB") for token in argv[:1]):
            return Assessment(False, "command substitution is the utility")
        utility = _utility_name(argv[0])
        if utility in DESTRUCTIVE or utility in SHELLS:
            return Assessment(False, f"destructive or unsupported utility {utility}")
        if utility == "sed" and any(token in IN_PLACE or token.startswith("--in-place") for token in argv[1:]):
            return Assessment(False, "sed in-place edit")
        if any(token in FIND_BANNED for token in argv):
            return Assessment(False, "destructive find action")
        if utility == "xargs" and any(_utility_name(token) in DESTRUCTIVE or _utility_name(token) in SHELLS for token in argv[1:]):
            return Assessment(False, "xargs invokes a destructive utility")
        table = option_tables().get(utility)
        if table is None:
            return Assessment(False, f"unsupported utility {utility}")
        error = _check_flags(utility, argv[1:], table)
        if error:
            return Assessment(False, error)
        error = _check_paths(utility, argv[1:])
        if error:
            return Assessment(False, error)
        for op, target in redirects:
            saw_redirect = True
            if op in WRITE_REDIRECTS and target and _banned_path(target, BANNED_REDIRECT_PREFIXES):
                return Assessment(False, f"redirect onto a system path {target}")
        tools.append(utility)
    composition = _composition(separators, saw_redirect)
    return Assessment(True, "ok", tools, composition, "manual_flags")


def _check_flags(utility: str, args: list[str], table: UtilityOptions) -> str | None:
    index = 0
    ended = False
    while index < len(args):
        token = args[index]
        if token.startswith("__SUB"):
            index += 1
            continue
        if ended or token == "--":
            ended = True
            index += 1
            continue
        if not token.startswith("-") or token == "-":
            index += 1
            continue
        if utility in {"head", "tail"} and _obsolete_count(token):
            index += 1
            continue
        name, inline, consumed, error = _match_option(token, table)
        if error or name is None:
            return error or f"unknown option {token} for {utility}"
        if inline or name in table.optional_arg or name not in table.required_arg:
            index += 1
            continue
        if consumed:
            index += 1
            continue
        if index + 1 >= len(args):
            return f"{name} is missing its argument"
        index += 2
    return None


def _match_option(token: str, table: UtilityOptions) -> tuple[str | None, bool, bool, str | None]:
    """Return flag, had an inline argument, consumed an attached argument, and an error."""
    if token.startswith("--"):
        name, sep, _value = token.partition("=")
        if name not in table.flags:
            return None, False, False, f"unknown option {name}"
        return name, bool(sep), False, None
    if token in table.flags:
        return token, False, False, None
    prefixes = sorted((flag for flag in table.flags if flag.startswith("-") and not flag.startswith("--")), key=len, reverse=True)
    for flag in prefixes:
        if token.startswith(flag) and len(token) > len(flag) and flag in table.required_arg:
            return flag, False, True, None
    if token.startswith("--"):
        return None, False, False, None
    body = token[1:]
    for pos, char in enumerate(body):
        flag = "-" + char
        if flag not in table.flags or len(flag) != 2:
            return None, False, False, f"unknown option -{char}"
        takes = flag in table.required_arg and flag not in table.optional_arg
        if takes and pos != len(body) - 1:
            return flag, False, True, None
    last = "-" + body[-1]
    takes = last in table.required_arg and last not in table.optional_arg
    return last, False, False, None


def _check_paths(utility: str, args: list[str]) -> str | None:
    if utility not in {"chmod", "mv", "cp", "ln", "install", "touch", "mkdir"}:
        return None
    prefixes = BANNED_CHMOD_PREFIXES if utility == "chmod" else BANNED_REDIRECT_PREFIXES
    for token in args:
        if token.startswith("-") or token.startswith("__SUB"):
            continue
        if _banned_path(token, prefixes):
            return f"{utility} target is a system path {token}"
    return None


def _banned_path(path: str, prefixes: tuple[str, ...]) -> bool:
    clean = path.rstrip("/") or "/"
    for prefix in prefixes:
        if clean == prefix or clean.startswith(prefix + "/"):
            return True
    return clean == "/"


def _obsolete_count(token: str) -> bool:
    digits = token[1:]
    return digits.isdigit() and digits != ""


def _parse_stage(tokens: list[str]) -> tuple[list[str], list[tuple[str, str | None]], str | None]:
    argv: list[str] = []
    redirects: list[tuple[str, str | None]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {">", ">>", "<", "2>", "2>>", "&>", "&>>", "2>&1", ">&"}:
            if token in {"2>&1", ">&"}:
                redirects.append((token, None))
                index += 1
                continue
            if index + 1 >= len(tokens):
                return [], [], "redirect is missing a target"
            redirects.append((token, tokens[index + 1]))
            index += 2
            continue
        argv.append(token)
        index += 1
    if not argv:
        return [], [], "stage has no command"
    return argv, redirects, None


def _split_stages(command: str) -> tuple[list[str], list[str]]:
    parts: list[str] = []
    seps: list[str] = []
    buf: list[str] = []
    quote = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote == "'":
            buf.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if quote == '"':
            buf.append(char)
            if char == "\\" and index + 1 < len(command):
                buf.append(command[index + 1])
                index += 2
                continue
            if char == '"':
                quote = None
            index += 1
            continue
        if char in {"'", '"'}:
            quote = char
            buf.append(char)
            index += 1
            continue
        if char == "\\" and index + 1 < len(command):
            buf.append(char)
            buf.append(command[index + 1])
            index += 2
            continue
        if command.startswith("||", index) or command.startswith("&&", index):
            parts.append("".join(buf).strip())
            seps.append(command[index : index + 2])
            buf = []
            index += 2
            continue
        if char in {"|", ";"}:
            parts.append("".join(buf).strip())
            seps.append(char)
            buf = []
            index += 1
            continue
        buf.append(char)
        index += 1
    if quote:
        raise ValueError("unbalanced quote")
    parts.append("".join(buf).strip())
    if len(parts) >= 2 and parts[-1] == "" and seps and seps[-1] == ";":
        parts.pop()
        seps.pop()
    if any(not part for part in parts):
        raise ValueError("empty pipeline stage")
    return parts, seps


def _extract_substitutions(command: str) -> tuple[str, list[str]]:
    chars: list[str] = []
    inners: list[str] = []
    quote = None
    index = 0
    while index < len(command):
        char = command[index]
        if quote == "'":
            chars.append(char)
            if char == "'":
                quote = None
            index += 1
            continue
        if quote == '"':
            if char == "\\" and index + 1 < len(command):
                chars.append(char)
                chars.append(command[index + 1])
                index += 2
                continue
            if char == '"':
                quote = None
                chars.append(char)
                index += 1
                continue
        if quote is None and char in {"'", '"'}:
            quote = char
            chars.append(char)
            index += 1
            continue
        if command.startswith("$(", index) or char == "`":
            inner, index = _read_substitution(command, index)
            chars.append(f"__SUB{len(inners)}__")
            inners.append(inner)
            continue
        chars.append(char)
        index += 1
    if quote:
        raise ValueError("unbalanced quote")
    return "".join(chars), inners


def _read_substitution(command: str, start: int) -> tuple[str, int]:
    if command.startswith("$(", start):
        depth = 1
        quote = None
        index = start + 2
        while index < len(command):
            char = command[index]
            if quote == "'":
                if char == "'":
                    quote = None
                index += 1
                continue
            if quote == '"':
                if char == "\\" and index + 1 < len(command):
                    index += 2
                    continue
                if char == '"':
                    quote = None
                index += 1
                continue
            if char in {"'", '"'}:
                quote = char
                index += 1
                continue
            if command.startswith("$(", index):
                depth += 1
                index += 2
                continue
            if char == "(":
                depth += 1
                index += 1
                continue
            if char == ")":
                depth -= 1
                index += 1
                if depth == 0:
                    return command[start + 2 : index - 1], index
                continue
            index += 1
        raise ValueError("unbalanced substitution")
    if command[start] == "`":
        index = start + 1
        while index < len(command):
            if command[index] == "\\" and index + 1 < len(command):
                index += 2
                continue
            if command[index] == "`":
                return command[start + 1 : index], index + 1
            index += 1
        raise ValueError("unbalanced backtick")
    raise ValueError("not a substitution")


def _collapse_ws(text: str) -> str:
    out: list[str] = []
    quote = None
    pending = False
    index = 0
    while index < len(text):
        char = text[index]
        if quote == "'":
            out.append(char)
            if char == "'":
                quote = None
            pending = False
            index += 1
            continue
        if quote == '"':
            out.append(char)
            if char == "\\" and index + 1 < len(text):
                out.append(text[index + 1])
                index += 2
                pending = False
                continue
            if char == '"':
                quote = None
            pending = False
            index += 1
            continue
        if char in {"'", '"'}:
            if pending and out:
                out.append(" ")
            pending = False
            quote = char
            out.append(char)
            index += 1
            continue
        if char.isspace():
            pending = True
            index += 1
            continue
        if pending and out:
            out.append(" ")
        pending = False
        out.append(char)
        index += 1
    return "".join(out).strip()


def _utility_name(token: str) -> str:
    name = token.rsplit("/", 1)[-1]
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _utility_names(command: str) -> list[str]:
    try:
        rewritten, _inners = _extract_substitutions(command)
        stages, _seps = _split_stages(rewritten)
    except ValueError:
        return []
    names: list[str] = []
    for stage in stages:
        try:
            tokens = shlex.split(stage, posix=True)
        except ValueError:
            return names
        argv, _redirects, error = _parse_stage(tokens)
        if error or not argv:
            return names
        names.append(_utility_name(argv[0]))
    return names


def _describe_simple(command: str) -> tuple[list[str], str]:
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return [], "single"
    stages: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token == "|":
            stages.append(current)
            current = []
        else:
            current.append(token)
    stages.append(current)
    tools = []
    saw_redirect = False
    for stage in stages:
        argv, redirects, error = _parse_stage(stage)
        if error or not argv:
            continue
        tools.append(_utility_name(argv[0]))
        saw_redirect = saw_redirect or bool(redirects)
    separators = ["|"] * (len(stages) - 1)
    return tools, _composition(separators, saw_redirect)


def _composition(separators: list[str], saw_redirect: bool) -> str:
    kinds = set(separators)
    if not separators and not saw_redirect:
        return "single"
    if kinds <= {"|"} and separators:
        return "pipe_redirect" if saw_redirect else "pipe"
    if not separators and saw_redirect:
        return "redirect"
    if saw_redirect:
        return "chain_redirect"
    return "chain"


def _head_tail_count(command: str) -> str | None:
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        return None
    for index, token in enumerate(tokens):
        if token in {"-n", "--lines"} and index + 1 < len(tokens):
            value = tokens[index + 1].lstrip("+-")
            if value.isdigit():
                return value
        if token.startswith("--lines="):
            value = token.split("=", 1)[1].lstrip("+-")
            if value.isdigit():
                return value
        if _obsolete_count(token):
            return token[1:]
    return None


def _integers(text: str) -> set[str]:
    found: set[str] = set()
    current = ""
    for char in text:
        if char.isdigit():
            current += char
        elif current:
            found.add(current)
            current = ""
    if current:
        found.add(current)
    return found
