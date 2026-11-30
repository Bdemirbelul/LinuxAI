"""Option tables extracted from GNU Texinfo manuals.

The manuals are read as source text. Option names are facts used to reject
unknown flags. The manual prose is not copied into the dataset.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from linuxai.paths import ROOT

MACRO_RE = re.compile(r"@macro\s+(\w+)(?:\{[^}]*\})?\s*(.*?)@end macro", re.DOTALL)
NODE_RE = re.compile(r"@node\s+")
OPINDEX_RE = re.compile(r"@opindex\s+(\S+)")
ITEM_RE = re.compile(r"^@itemx?\s+(.+)$", re.MULTILINE)
INVOCATION_RE = re.compile(r"^([A-Za-z0-9_.+-]+)\s+invocation\b")
LONG_RE = re.compile(r"--[A-Za-z0-9][A-Za-z0-9-]*")
SHORT_RE = re.compile(r"(?<![\w-])-([0-9A-Za-z])\b")


@dataclass
class UtilityOptions:
    flags: set[str] = field(default_factory=set)
    required_arg: set[str] = field(default_factory=set)
    optional_arg: set[str] = field(default_factory=set)
    source: str = ""


def _expand_macros(text: str) -> str:
    macros: dict[str, str] = {}
    for match in MACRO_RE.finditer(text):
        macros[match.group(1)] = match.group(2)
    body = MACRO_RE.sub("", text)
    for _ in range(12):
        changed = False
        for name, replacement in macros.items():
            pattern = re.compile(rf"@{name}\b(?:\{{[^}}]*\}})?")
            body, count = pattern.subn(lambda _match, repl=replacement: repl, body)
            changed = changed or count > 0
        if not changed:
            break
    return body


def _flags_on_item(line: str) -> list[tuple[str, str]]:
    """Return (flag, kind) where kind is required, optional, or none."""
    found: list[tuple[str, str]] = []
    for match in LONG_RE.finditer(line):
        flag = match.group(0)
        tail = line[match.end() :]
        found.append((flag, _arg_kind(tail)))
    for match in SHORT_RE.finditer(line):
        flag = "-" + match.group(1)
        tail = line[match.end() :]
        found.append((flag, _arg_kind(tail)))
    return found


def _arg_kind(tail: str) -> str:
    if tail.startswith("[="):
        return "optional"
    if "@var" in tail or tail.startswith("="):
        return "required"
    return "none"


def parse_invocation_manual(path: Path) -> dict[str, UtilityOptions]:
    text = _expand_macros(path.read_text(encoding="utf-8", errors="replace"))
    sections = NODE_RE.split(text)
    tables: dict[str, UtilityOptions] = {}
    current: UtilityOptions | None = None
    for section in sections[1:]:
        title = section.splitlines()[0].strip()
        match = INVOCATION_RE.match(title)
        if match:
            current = tables.setdefault(match.group(1), UtilityOptions(source=str(path.relative_to(ROOT))))
        if current is None:
            continue
        for flag in OPINDEX_RE.findall(section):
            if flag.startswith("-"):
                current.flags.add(flag)
        for item in ITEM_RE.findall(section):
            for flag, kind in _flags_on_item(item):
                current.flags.add(flag)
                if kind == "required":
                    current.required_arg.add(flag)
                elif kind == "optional":
                    current.optional_arg.add(flag)
    return tables


def parse_opindex_manual(path: Path, utilities: dict[str, str]) -> dict[str, UtilityOptions]:
    """Assign every @opindex in a manual to a utility when a section names it.

    `utilities` maps a node-title substring to the utility name.
    """
    text = _expand_macros(path.read_text(encoding="utf-8", errors="replace"))
    sections = NODE_RE.split(text)
    tables: dict[str, UtilityOptions] = {}
    for section in sections[1:]:
        title = section.splitlines()[0].strip().lower()
        owners = [utility for needle, utility in utilities.items() if needle in title]
        if not owners:
            continue
        flags = [flag for flag in OPINDEX_RE.findall(section) if flag.startswith("-")]
        item_flags: list[tuple[str, str]] = []
        for item in ITEM_RE.findall(section):
            item_flags.extend(_flags_on_item(item))
        for utility in owners:
            table = tables.setdefault(utility, UtilityOptions(source=str(path.relative_to(ROOT))))
            table.flags.update(flags)
            for flag, kind in item_flags:
                table.flags.add(flag)
                if kind == "required":
                    table.required_arg.add(flag)
                elif kind == "optional":
                    table.optional_arg.add(flag)
    return tables


def _merge(base: dict[str, UtilityOptions], extra: dict[str, UtilityOptions]) -> None:
    for name, table in extra.items():
        current = base.setdefault(name, UtilityOptions())
        current.flags |= table.flags
        current.required_arg |= table.required_arg
        current.optional_arg |= table.optional_arg
        if table.source:
            current.source = table.source if not current.source else current.source + ";" + table.source


def parse_manual_flags(text: str, source: str) -> UtilityOptions:
    table = UtilityOptions(source=source)
    for item in ITEM_RE.findall(text):
        for flag, kind in _flags_on_item(item):
            table.flags.add(flag)
            if kind == "required":
                table.required_arg.add(flag)
            elif kind == "optional":
                table.optional_arg.add(flag)
    for raw in OPINDEX_RE.findall(text):
        flag = raw.split("=")[0]
        if not flag.startswith("-"):
            continue
        table.flags.add(flag)
        if "=" in raw or "@var" in raw:
            table.required_arg.add(flag)
    for match in re.finditer(r"@deffnx?\s+\w+\s+(-{1,2}[A-Za-z0-9][\w-]*)(.*)", text):
        flag = match.group(1)
        rest = match.group(2).strip()
        table.flags.add(flag)
        if "[=" in rest:
            table.optional_arg.add(flag)
        elif rest and not rest.startswith("@"):
            table.required_arg.add(flag)
        elif "@var" in rest:
            table.required_arg.add(flag)
    return table


def _slice_manual(text: str, start: str, end: str | None) -> str:
    begin = text.find(start)
    if begin < 0:
        return ""
    if end is None:
        return text[begin:]
    finish = text.find(end, begin + len(start))
    if finish < 0:
        return text[begin:]
    return text[begin:finish]


def load_option_tables() -> dict[str, UtilityOptions]:
    sources = ROOT / "data" / "sources"
    tables: dict[str, UtilityOptions] = {}
    coreutils = sources / "coreutils" / "coreutils.texi"
    if _real_texi(coreutils):
        _merge(tables, parse_invocation_manual(coreutils))
    find_manual = sources / "findutils" / "find.texi"
    if _real_texi(find_manual):
        find_text = find_manual.read_text(encoding="utf-8", errors="replace")
        source = str(find_manual.relative_to(ROOT))
        find_part = _slice_manual(find_text, "@node find Expressions", "@node Invoking locate")
        invoking = _slice_manual(find_text, "@node Invoking find", "@node Invoking locate")
        tables["find"] = parse_manual_flags(find_part + "\n" + invoking, source)
        locate = _slice_manual(find_text, "@node Invoking locate", "@node Invoking updatedb")
        tables["locate"] = parse_manual_flags(locate, source)
        xargs = _slice_manual(find_text, "@node Invoking xargs", None)
        tables["xargs"] = parse_manual_flags(xargs, source)
    grep_manual = sources / "grep" / "grep.texi"
    if _real_texi(grep_manual):
        parsed = parse_manual_flags(grep_manual.read_text(encoding="utf-8", errors="replace"), str(grep_manual.relative_to(ROOT)))
        for name in ("grep", "egrep", "fgrep"):
            tables[name] = UtilityOptions(set(parsed.flags), set(parsed.required_arg), set(parsed.optional_arg), parsed.source)
    sed_manual = sources / "sed" / "sed.texi"
    if _real_texi(sed_manual):
        tables["sed"] = parse_manual_flags(sed_manual.read_text(encoding="utf-8", errors="replace"), str(sed_manual.relative_to(ROOT)))
    for table in tables.values():
        table.flags.update({"--help", "--version", "--"})
    return tables


def _real_texi(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 1000:
        return False
    head = path.read_text(encoding="utf-8", errors="replace")[:400].lower()
    return "@node" in head or "texinfo" in head or "@setfilename" in head
