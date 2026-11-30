"""Grammar for the Linux commands this project generates and accepts.

The validator is a syntax check for a closed set of tools. It does not execute
anything. Redirect targets that would overwrite system directories are rejected
so a later execution sprint cannot be handed those strings by accident.
"""

from __future__ import annotations

import re
import shlex
from typing import Iterable

ALLOWED_TOOLS = frozenset(
    {"find", "grep", "awk", "sed", "sort", "head", "tail", "wc", "chmod", "ls", "du", "df", "ps", "free"}
)

REDIR_OPS = frozenset({">", ">>", "<", "2>", "2>>", "2>&1"})
FORBIDDEN_SUBSTRINGS = ("$(", "`", "\n", "\r", ";", "&&", "||", "<(", ">(", "${", "\x00")
MODE_RE = re.compile(r"^(?:[0-7]{3,4}|[ugoa]*[+-=][rwxXst]+(?:,[ugoa]*[+-=][rwxXst]+)*)$")
PATH_RE = re.compile(r"[A-Za-z0-9_./~*?\-+\[\]]+")
REDIRECT_RE = re.compile(r"[A-Za-z0-9_./~+\-]+")
FIND_TAKES_ARG = {
    "-name",
    "-iname",
    "-type",
    "-mtime",
    "-size",
    "-user",
    "-perm",
    "-path",
    "-regex",
    "-maxdepth",
    "-mindepth",
    "-group",
}
FIND_FLAGS = {"-empty", "-executable", "-readable", "-writable", "-L", "-P", "-H", "-and", "-or", "-o", "-a", "-not", "!", "(", ")"}
FIND_BANNED = {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint", "-fprintf", "-fls"}
PS_BSD = {"aux", "axu"}
PS_COLUMNS = {"pid", "ppid", "user", "uid", "cmd", "comm", "args", "%cpu", "%mem", "stat", "time", "etime", "nlwp"}
BANNED_REDIRECT_PREFIXES = ("/etc", "/boot", "/bin", "/sbin", "/usr", "/dev", "/proc", "/sys", "/lib", "/lib64", "/root")
BANNED_CHMOD_PREFIXES = BANNED_REDIRECT_PREFIXES + ("/var",)


def render_command(
    stages: list[list[str]],
    redirects: list[tuple[int, str, str | None]] | None = None,
) -> str:
    """Render argv stages and spaced shell operators. Operators are not quoted."""
    redirects = redirects or []
    if not stages:
        raise ValueError("at least one stage is required")
    parts: list[str] = []
    for index, argv in enumerate(stages):
        if not argv:
            raise ValueError("empty stage")
        if index:
            parts.append("|")
        parts.extend(shlex.quote(token) for token in argv)
        for stage_index, op, target in redirects:
            if stage_index != index:
                continue
            if op not in REDIR_OPS:
                raise ValueError(f"unsupported redirect {op}")
            parts.append(op)
            if op != "2>&1":
                if target is None:
                    raise ValueError(f"{op} needs a target")
                parts.append(shlex.quote(target))
    return " ".join(parts)


def validate_command(command: str) -> tuple[bool, str]:
    if not isinstance(command, str) or not command.strip():
        return False, "empty"
    if command != command.strip():
        return False, "surrounding whitespace"
    if len(command) > 500:
        return False, "too long"
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in command:
            return False, f"forbidden sequence {bad!r}"
    without_fd = command.replace("2>&1", "")
    if "&" in without_fd:
        return False, "unexpected &"
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError as exc:
        return False, f"quoting: {exc}"
    if not tokens:
        return False, "no tokens"
    stages: list[list[str]] = []
    current: list[str] = []
    for token in tokens:
        if token == "|":
            if not current:
                return False, "empty pipeline stage"
            stages.append(current)
            current = []
        else:
            current.append(token)
    if not current:
        return False, "trailing pipe"
    stages.append(current)
    if len(stages) > 4:
        return False, "pipeline longer than 4 stages"
    for stage in stages:
        parsed, error = _parse_stage(stage)
        if error or parsed is None:
            return False, error or "bad stage"
        argv, redirects = parsed
        ok, reason = _validate_argv(argv)
        if not ok:
            return False, reason
        ok, reason = _validate_redirects(redirects)
        if not ok:
            return False, reason
    return True, "ok"


def _parse_stage(tokens: list[str]) -> tuple[tuple[list[str], list[tuple[str, str | None]]], str | None] | tuple[None, str]:
    argv: list[str] = []
    redirects: list[tuple[str, str | None]] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in REDIR_OPS:
            if token == "2>&1":
                redirects.append((token, None))
                index += 1
                continue
            if index + 1 >= len(tokens):
                return None, "redirect is missing a target"
            target = tokens[index + 1]
            if target in REDIR_OPS:
                return None, "redirect target is another operator"
            redirects.append((token, target))
            index += 2
            continue
        if token[:1] in {"<", ">"} or token.startswith("2>"):
            return None, "redirect operators must be separate tokens"
        argv.append(token)
        index += 1
    if not argv:
        return None, "stage has no command"
    return (argv, redirects), None


def _validate_redirects(redirects: list[tuple[str, str | None]]) -> tuple[bool, str]:
    seen: set[str] = set()
    for op, target in redirects:
        if op in seen:
            return False, f"repeated redirect {op}"
        seen.add(op)
        if op == "2>&1":
            continue
        if target is None:
            return False, f"missing target for {op}"
        if op == "<":
            if not _valid_input_path(target):
                return False, "bad input redirect"
            continue
        if not _safe_redirect_target(target):
            return False, f"unsafe or invalid redirect target for {op}"
    if "<" in seen and (">" in seen or ">>" in seen):
        return False, "input and output redirection are combined"
    if ">" in seen and ">>" in seen:
        return False, "both truncate and append redirects"
    return True, "ok"


def _valid_input_path(path: str) -> bool:
    return bool(REDIRECT_RE.fullmatch(path)) and not path.startswith("-") and path not in {"", ".", ".."}


def _safe_redirect_target(path: str) -> bool:
    if not REDIRECT_RE.fullmatch(path) or path.startswith("-") or path in {"", ".", ".."}:
        return False
    if path in {"/etc", "/boot", "/bin", "/sbin", "/usr", "/dev", "/proc", "/sys", "/root"}:
        return False
    return not path.startswith(tuple(prefix + "/" for prefix in BANNED_REDIRECT_PREFIXES))


def _safe_chmod_path(path: str) -> bool:
    if not _valid_path(path):
        return False
    if path in {"/etc", "/boot", "/bin", "/sbin", "/usr", "/dev", "/proc", "/sys", "/root", "/var"}:
        return False
    return not path.startswith(tuple(prefix + "/" for prefix in BANNED_CHMOD_PREFIXES))


def _valid_path(path: str) -> bool:
    return bool(path) and not path.startswith("-") and bool(PATH_RE.fullmatch(path)) and len(path) <= 180


def _valid_pattern(pattern: str) -> bool:
    if not pattern or pattern.startswith("-") or len(pattern) > 180:
        return False
    if any(piece in pattern for piece in ("\n", "\r", "\x00", "`", "$(", "${")):
        return False
    return True


def _validate_argv(argv: list[str]) -> tuple[bool, str]:
    tool = argv[0]
    if tool not in ALLOWED_TOOLS:
        return False, f"tool not allowed: {tool}"
    args = argv[1:]
    validator = {
        "ls": _validate_ls,
        "find": _validate_find,
        "grep": _validate_grep,
        "awk": _validate_awk,
        "sed": _validate_sed,
        "sort": _validate_sort,
        "head": lambda rest: _validate_head_tail(rest, "head"),
        "tail": lambda rest: _validate_head_tail(rest, "tail"),
        "wc": _validate_wc,
        "chmod": _validate_chmod,
        "du": _validate_du,
        "df": _validate_df,
        "ps": _validate_ps,
        "free": _validate_free,
    }[tool]
    return validator(args)


def _parse_options(
    args: list[str],
    short_bool: set[str],
    short_arg: set[str],
    long_bool: set[str],
    long_arg: set[str],
) -> tuple[list[tuple[str, str | None]], list[str], str | None]:
    found: list[tuple[str, str | None]] = []
    positionals: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        if token == "--":
            positionals.extend(args[index + 1 :])
            break
        if token.startswith("--"):
            name, eq, value = token.partition("=")
            if name in long_arg:
                if not eq:
                    if index + 1 >= len(args):
                        return [], [], f"missing value for {name}"
                    value = args[index + 1]
                    index += 2
                else:
                    index += 1
                if value == "":
                    return [], [], f"empty value for {name}"
                found.append((name, value))
                continue
            if name in long_bool and not eq:
                found.append((name, None))
                index += 1
                continue
            return [], [], f"unknown option {token}"
        if token.startswith("-") and len(token) > 1:
            chars = token[1:]
            cursor = 0
            while cursor < len(chars):
                char = chars[cursor]
                if char in short_arg:
                    rest = chars[cursor + 1 :]
                    if rest:
                        found.append((f"-{char}", rest))
                        index += 1
                    else:
                        if index + 1 >= len(args):
                            return [], [], f"missing value for -{char}"
                        found.append((f"-{char}", args[index + 1]))
                        index += 2
                    break
                if char in short_bool:
                    found.append((f"-{char}", None))
                    cursor += 1
                    if cursor == len(chars):
                        index += 1
                    continue
                return [], [], f"unknown flag -{char}"
            continue
        positionals.append(token)
        index += 1
    return found, positionals, None


def _paths_ok(paths: Iterable[str]) -> bool:
    return all(_valid_path(path) for path in paths)


def _validate_ls(args: list[str]) -> tuple[bool, str]:
    _found, positionals, error = _parse_options(
        args,
        set("lahRtSrd1iA"),
        set(),
        {"--all", "--human-readable", "--recursive", "--directory"},
        set(),
    )
    if error:
        return False, error
    if not _paths_ok(positionals):
        return False, "bad ls path"
    return True, "ok"


def _validate_find(args: list[str]) -> tuple[bool, str]:
    index = 0
    while index < len(args) and not args[index].startswith("-") and args[index] not in {"(", ")", "!"}:
        if not _valid_path(args[index]):
            return False, "bad find path"
        index += 1
    while index < len(args):
        token = args[index]
        if token in FIND_BANNED:
            return False, f"banned find predicate {token}"
        if token in FIND_FLAGS:
            index += 1
            continue
        if token in FIND_TAKES_ARG:
            if index + 1 >= len(args):
                return False, f"missing value for {token}"
            value = args[index + 1]
            if not _valid_find_value(token, value):
                return False, f"bad value for {token}"
            index += 2
            continue
        return False, f"bad find token {token}"
    return True, "ok"


def _valid_find_value(flag: str, value: str) -> bool:
    if flag in {"-name", "-iname", "-path", "-regex"}:
        return _valid_pattern(value)
    if flag == "-type":
        return value in set("fdlbcps")
    if flag in {"-maxdepth", "-mindepth"}:
        return value.isdigit() and int(value) <= 64
    if flag == "-mtime":
        return bool(re.fullmatch(r"[+-]?\d{1,5}", value))
    if flag == "-size":
        return bool(re.fullmatch(r"[+-]?\d{1,6}[bcwkMG]?", value))
    if flag in {"-user", "-group"}:
        return bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,31}", value))
    if flag == "-perm":
        return bool(MODE_RE.fullmatch(value))
    return False


def _validate_grep(args: list[str]) -> tuple[bool, str]:
    found, positionals, error = _parse_options(
        args,
        set("inrRlcvwEFHoI"),
        set("eABCm"),
        {
            "--ignore-case",
            "--line-number",
            "--recursive",
            "--files-with-matches",
            "--count",
            "--invert-match",
            "--word-regexp",
            "--extended-regexp",
            "--fixed-strings",
            "--only-matching",
        },
        {"--regexp", "--include", "--exclude", "--max-count", "--after-context", "--before-context", "--context"},
    )
    if error:
        return False, error
    explicit = [value for flag, value in found if flag in {"-e", "--regexp"} and value is not None]
    numeric_flags = {"-A", "-B", "-C", "-m", "--max-count", "--after-context", "--before-context", "--context"}
    for flag, value in found:
        if flag in numeric_flags:
            if value is None or not value.isdigit() or not (0 <= int(value) <= 100000):
                return False, f"bad numeric value for {flag}"
        if flag in {"--include", "--exclude"} and (value is None or not _valid_pattern(value)):
            return False, f"bad value for {flag}"
    if explicit:
        if not all(_valid_pattern(pattern) for pattern in explicit):
            return False, "bad -e pattern"
        if not _paths_ok(positionals):
            return False, "bad grep path"
        return True, "ok"
    if not positionals or not _valid_pattern(positionals[0]):
        return False, "missing grep pattern"
    if not _paths_ok(positionals[1:]):
        return False, "bad grep path"
    return True, "ok"


def _validate_awk(args: list[str]) -> tuple[bool, str]:
    index = 0
    program = None
    files: list[str] = []
    while index < len(args):
        token = args[index]
        if token == "-F":
            if index + 1 >= len(args) or not _valid_separator(args[index + 1]):
                return False, "bad awk separator"
            index += 2
            continue
        if token.startswith("-F") and len(token) > 2:
            if not _valid_separator(token[2:]):
                return False, "bad awk separator"
            index += 1
            continue
        if token == "-v":
            if index + 1 >= len(args) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*=[A-Za-z0-9_./:-]+", args[index + 1]):
                return False, "bad awk -v"
            index += 2
            continue
        if token.startswith("-"):
            return False, f"unknown awk option {token}"
        if program is None:
            if not _valid_awk_program(token):
                return False, "bad awk program"
            program = token
            index += 1
            continue
        files.append(token)
        index += 1
    if program is None:
        return False, "missing awk program"
    if not _paths_ok(files):
        return False, "bad awk file"
    return True, "ok"


def _valid_separator(value: str) -> bool:
    return bool(value) and len(value) <= 4 and "\n" not in value and not value.startswith("-")


def _valid_awk_program(program: str) -> bool:
    if not program or len(program) > 160:
        return False
    if any(piece in program for piece in ("system(", "getline", "`", "$(", "${", "\n")):
        return False
    return program.count("{") == program.count("}") and "{" in program and "}" in program


def _validate_sed(args: list[str]) -> tuple[bool, str]:
    found, positionals, error = _parse_options(
        args,
        set("nrE"),
        set("e"),
        {"--quiet", "--silent", "--regexp-extended"},
        set(),
    )
    if error:
        return False, error
    scripts = [value for flag, value in found if flag == "-e" and value is not None]
    files = positionals
    if not scripts:
        if not positionals:
            return False, "missing sed script"
        scripts = [positionals[0]]
        files = positionals[1:]
    if not all(_valid_sed_script(script) for script in scripts):
        return False, "bad sed script"
    if not _paths_ok(files):
        return False, "bad sed file"
    return True, "ok"


def _valid_sed_script(script: str) -> bool:
    if not script or len(script) > 160 or any(piece in script for piece in ("\n", "`", "$(", "${")):
        return False
    if re.fullmatch(r"\d+(?:,\d+)?p", script):
        return True
    if re.fullmatch(r"/[^/\n]{1,40}/d", script):
        return True
    return bool(re.fullmatch(r"s/[^/\n]{1,40}/[^/\n]{0,40}/g?", script))


def _validate_sort(args: list[str]) -> tuple[bool, str]:
    found, positionals, error = _parse_options(
        args,
        set("nruhVfb"),
        set("kto"),
        {"--numeric-sort", "--reverse", "--unique", "--human-numeric-sort", "--version-sort", "--ignore-case"},
        {"--key", "--field-separator", "--output"},
    )
    if error:
        return False, error
    for flag, value in found:
        if flag in {"-k", "--key"} and (value is None or not re.fullmatch(r"\d+(?:,\d+)?[nrhb]?", value)):
            return False, "bad sort key"
        if flag in {"-t", "--field-separator"} and (value is None or len(value) != 1):
            return False, "bad sort separator"
        if flag in {"-o", "--output"} and (value is None or not _safe_redirect_target(value)):
            return False, "bad sort output"
    if not _paths_ok(positionals):
        return False, "bad sort file"
    return True, "ok"


def _validate_head_tail(args: list[str], tool: str) -> tuple[bool, str]:
    short_bool = set("q")
    if tool == "tail":
        short_bool.add("f")
    found, positionals, error = _parse_options(args, short_bool, set("nc"), set(), set())
    if error:
        return False, error
    for flag, value in found:
        if flag == "-n":
            if value is None:
                return False, "missing count"
            if tool == "tail" and value.startswith("+"):
                if not value[1:].isdigit() or not (1 <= int(value[1:]) <= 1000000):
                    return False, "bad tail start"
            elif not value.isdigit() or not (1 <= int(value) <= 1000000):
                return False, "bad count"
        if flag == "-c":
            if value is None or not value.isdigit() or int(value) < 1:
                return False, "bad byte count"
    if not _paths_ok(positionals):
        return False, f"bad {tool} file"
    return True, "ok"


def _validate_wc(args: list[str]) -> tuple[bool, str]:
    _found, positionals, error = _parse_options(
        args,
        set("lwcmL"),
        set(),
        {"--lines", "--words", "--bytes", "--chars"},
        set(),
    )
    if error:
        return False, error
    if not _paths_ok(positionals):
        return False, "bad wc file"
    return True, "ok"


def _validate_chmod(args: list[str]) -> tuple[bool, str]:
    index = 0
    while index < len(args) and args[index].startswith("-"):
        token = args[index]
        if token in {"-R", "-v", "--recursive"} or re.fullmatch(r"-[Rv]+", token):
            index += 1
            continue
        return False, f"unknown chmod option {token}"
    if index >= len(args):
        return False, "missing chmod mode"
    mode = args[index]
    if not MODE_RE.fullmatch(mode):
        return False, "bad chmod mode"
    paths = args[index + 1 :]
    if not paths:
        return False, "missing chmod path"
    if not all(_safe_chmod_path(path) for path in paths):
        return False, "unsafe chmod path"
    return True, "ok"


def _validate_du(args: list[str]) -> tuple[bool, str]:
    found, positionals, error = _parse_options(
        args,
        set("hsackmx"),
        set("d"),
        {"--human-readable", "--summarize", "--all", "--total"},
        {"--max-depth"},
    )
    if error:
        return False, error
    for flag, value in found:
        if flag in {"-d", "--max-depth"} and (value is None or not value.isdigit() or int(value) > 64):
            return False, "bad du depth"
    if not _paths_ok(positionals):
        return False, "bad du path"
    return True, "ok"


def _validate_df(args: list[str]) -> tuple[bool, str]:
    _found, positionals, error = _parse_options(
        args,
        set("hTiakPm"),
        set(),
        {"--human-readable", "--print-type"},
        set(),
    )
    if error:
        return False, error
    if not _paths_ok(positionals):
        return False, "bad df path"
    return True, "ok"


def _validate_ps(args: list[str]) -> tuple[bool, str]:
    if args in (["aux"], ["axu"]):
        return True, "ok"
    found, positionals, error = _parse_options(args, set("ef"), set("upo"), set(), set())
    if error:
        return False, error
    if positionals:
        return False, "unexpected ps positional"
    for flag, value in found:
        if flag == "-u" and (value is None or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]{0,31}", value)):
            return False, "bad ps user"
        if flag == "-p" and (value is None or not value.isdigit() or int(value) < 1):
            return False, "bad ps pid"
        if flag == "-o":
            if value is None:
                return False, "bad ps columns"
            columns = value.split(",")
            if not columns or any(column not in PS_COLUMNS for column in columns):
                return False, "bad ps columns"
    return True, "ok"


def _validate_free(args: list[str]) -> tuple[bool, str]:
    found, positionals, error = _parse_options(
        args,
        set("bkmgltwh"),
        set("sc"),
        {"--bytes", "--kibi", "--mebi", "--gibi", "--human", "--total", "--wide", "--lohi"},
        {"--seconds", "--count"},
    )
    if error:
        return False, error
    if positionals:
        return False, "unexpected free positional"
    units = [flag for flag, _value in found if flag in {"-b", "-k", "-m", "-g", "-h", "--bytes", "--kibi", "--mebi", "--gibi", "--human"}]
    if len(units) > 1:
        return False, "conflicting free units"
    for flag, value in found:
        if flag in {"-s", "-c", "--seconds", "--count"}:
            if value is None or not value.isdigit() or int(value) < 1 or int(value) > 10:
                return False, f"bad value for {flag}"
    return True, "ok"
