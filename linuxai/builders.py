"""Sample valid natural-language / command pairs from checked templates."""

from __future__ import annotations

import random

from linuxai.phrasing import verb_phrase
from linuxai.validate import render_command, validate_command

DIRS = [
    "/var/log",
    "/var/log/nginx",
    "/var/log/apache2",
    "/home/alice",
    "/home/alice/projects",
    "/home/alice/docs",
    "/home/bob",
    "/home/bob/docs",
    "/tmp",
    "/opt/app",
    "/opt/app/logs",
    "/srv/data",
    "/srv/www",
    "/backup",
    "/backup/daily",
    "/mnt/data",
    ".",
    "./src",
    "./logs",
    "~/projects",
    "~/downloads",
    "/home/alice/bin",
    "/opt/app/bin",
    "/var/tmp",
    "/srv/data/incoming",
]

FILES = [
    "/var/log/syslog",
    "/var/log/auth.log",
    "/var/log/nginx/access.log",
    "/var/log/nginx/error.log",
    "/var/log/apache2/access.log",
    "/var/log/apache2/error.log",
    "/home/alice/notes.txt",
    "/home/alice/projects/readme.txt",
    "/home/bob/docs/report.txt",
    "/home/bob/docs/todo.txt",
    "/tmp/data.csv",
    "/tmp/names.txt",
    "/opt/app/logs/app.log",
    "/opt/app/config.yaml",
    "/srv/data/events.csv",
    "/srv/www/index.html",
    "/etc/passwd",
    "/etc/hosts",
    "/backup/daily/files.txt",
    "./README.md",
    "./src/main.py",
    "./logs/debug.log",
    "notes.txt",
    "data.csv",
    "errors.log",
]

PATTERNS = [
    "ERROR",
    "WARN",
    "FATAL",
    "TODO",
    "FIXME",
    "timeout",
    "exception",
    "failed",
    "404",
    "500",
    "refused",
    "started",
    "deprecated",
    "root",
    "debug",
]

FIND_NAMES = [
    "*.log",
    "*.txt",
    "*.py",
    "*.conf",
    "*.csv",
    "*.json",
    "error.log",
    "access.log",
    "syslog",
    "notes.txt",
    "README.md",
    "config.yaml",
    "app.log",
    "debug.log",
    "*.sh",
    "data.csv",
    "*.bak",
    "backup.tar",
]

USERS = ["alice", "bob", "www-data", "nginx", "deploy"]
CHMOD_FILES = [
    "/home/alice/bin/deploy.sh",
    "/home/alice/bin/backup.sh",
    "/home/alice/projects/run.sh",
    "/home/bob/bin/sync.sh",
    "/home/bob/docs/notes.txt",
    "/opt/app/bin/start.sh",
    "/opt/app/bin/stop.sh",
    "./scripts/run.sh",
    "./scripts/build.sh",
    "deploy.sh",
    "run.sh",
    "/tmp/linuxai-out/script.sh",
    "/home/alice/projects/Makefile",
    "/opt/app/bin/healthcheck.sh",
]
CHMOD_DIRS = [
    "/home/alice/projects",
    "/home/alice/bin",
    "/home/bob/projects",
    "/home/bob/bin",
    "/opt/app",
    "/opt/app/bin",
    "./scripts",
    "./src",
]
MODES = ["644", "755", "600", "640", "750", "700", "664", "444", "u+x", "u+rx", "g+r", "a-w", "go-rwx", "u+rwx"]
COUNTS = ["5", "10", "20", "50", "100", "200"]
PIDS = [
    "1", "2", "10", "42", "50", "64", "80", "99", "100", "128",
    "200", "256", "300", "400", "500", "512", "600", "700", "800", "900",
    "1000", "1024", "1111", "1234", "1337", "1500", "2000", "2048", "3000", "4096",
    "5000", "5432", "6000", "7000", "8080", "8443", "9000", "9090", "9999", "32768",
]

LS_STYLES = [
    ([], "a plain listing"),
    (["-l"], "a long listing"),
    (["-a"], "a listing that includes hidden entries"),
    (["-l", "-a"], "a long listing that includes hidden entries"),
    (["-l", "-a", "-h"], "a long human-readable listing that includes hidden entries"),
    (["-l", "-h"], "a long human-readable listing"),
    (["-l", "-t"], "a long listing sorted by modification time"),
    (["-l", "-S"], "a long listing sorted by size"),
    (["-R"], "a recursive listing"),
    (["-d"], "a listing of the directory itself"),
    (["-1"], "a single-column listing"),
]

AWK_PROGRAMS = [
    ("{print $1}", "print the first field"),
    ("{print $2}", "print the second field"),
    ("{print $NF}", "print the last field"),
    ("{print NR, $1}", "print the record number and the first field"),
    ('$1=="ERROR" {print $0}', "print the whole line when the first field is ERROR"),
    ("NR>1 {print $1}", "print the first field of every line after the first"),
]

AWK_SEPARATORS = [
    (None, "with the default field separator"),
    (",", "with comma as the field separator"),
    (":", "with colon as the field separator"),
    (" ", "with a single space as the field separator"),
]

SED_SCRIPTS = [
    ("s/ERROR/ERR/g", "replace ERROR with ERR on every match"),
    ("s/WARN/WARNING/g", "replace WARN with WARNING on every match"),
    ("s/foo/bar/g", "replace foo with bar on every match"),
    ("s/foo/bar/", "replace foo with bar on the first match of each line"),
    ("s/debug/info/g", "replace debug with info on every match"),
    ("s/localhost/127.0.0.1/g", "replace localhost with 127.0.0.1 on every match"),
    ("s/TODO/DONE/g", "replace TODO with DONE on every match"),
    ("1,20p", "print only lines 1 through 20"),
    ("10,40p", "print only lines 10 through 40"),
    ("1,5p", "print only lines 1 through 5"),
    ("/DEBUG/d", "delete lines that contain DEBUG"),
    ("/TODO/d", "delete lines that contain TODO"),
]

PS_COLUMNS = [
    ("pid,user,cmd", "pid, user, and command columns for every process"),
    ("pid,ppid,cmd", "pid, parent pid, and command columns for every process"),
    ("user,pid,%cpu,%mem,cmd", "user, pid, cpu, memory, and command columns for every process"),
    ("pid,stat,time,cmd", "pid, state, time, and command columns for every process"),
]


def _pack(category: str, kind: str, command: str, slots: dict[str, str], tools: list[str], composition: str) -> dict:
    for value in slots.values():
        if "{" in value or "}" in value:
            raise ValueError(f"slot contains braces: {value}")
    ok, reason = validate_command(command)
    if not ok:
        raise ValueError(f"builder emitted invalid command {command!r}: {reason}")
    return {
        "category": category,
        "kind": kind,
        "command": command,
        "slots": slots,
        "tools": tools,
        "composition": composition,
    }


def _file_source(path: str) -> str:
    return f"the file {path}"


def _ls(rng: random.Random, path: str | None = None) -> tuple[list[str], dict[str, str]]:
    flags, style = rng.choice(LS_STYLES)
    path = path or rng.choice(DIRS)
    return ["ls", *flags, path], {"path": path, "style": style}


def _find(rng: random.Random) -> tuple[list[str], dict[str, str]]:
    path = rng.choice(DIRS)
    argv = ["find", path]
    bits: list[str] = []
    if rng.random() < 0.45:
        depth = rng.choice(["1", "2", "3"])
        argv += ["-maxdepth", depth]
        bits.append(f"limited to depth {depth}")
    type_word = None
    if rng.random() < 0.75:
        kind = rng.choice(["f", "d"])
        argv += ["-type", kind]
        type_word = "regular files" if kind == "f" else "directories"
    else:
        type_word = "entries"
    if rng.random() < 0.8:
        name = rng.choice(FIND_NAMES)
        flag = "-iname" if rng.random() < 0.25 else "-name"
        argv += [flag, name]
        named = f"named '{name}'" if flag == "-name" else f"whose name matches '{name}' ignoring case"
        type_word = f"{type_word} {named}"
    bits.insert(0, type_word)
    if rng.random() < 0.25:
        user = rng.choice(USERS)
        argv += ["-user", user]
        bits.append(f"owned by {user}")
    if rng.random() < 0.3:
        size = rng.choice(["+10M", "+1M", "-1M", "+100k", "+1G", "-500c"])
        argv += ["-size", size]
        bits.append(f"with size {size}")
    if rng.random() < 0.3:
        age = rng.choice(["-1", "-7", "-14", "+30", "0"])
        argv += ["-mtime", age]
        bits.append(f"with mtime {age}")
    if rng.random() < 0.15:
        perm = rng.choice(["644", "755", "600", "u+x"])
        argv += ["-perm", perm]
        bits.append(f"with permissions {perm}")
    if rng.random() < 0.12:
        flag = rng.choice(["-empty", "-executable"])
        argv.append(flag)
        bits.append("that are empty" if flag == "-empty" else "that are executable")
    if len(argv) == 2:
        argv += ["-type", "f"]
        bits = ["regular files"]
    criteria = bits[0] if len(bits) == 1 else ", ".join(bits[:-1]) + " and " + bits[-1]
    return argv, {"path": path, "criteria": criteria}


def _grep_flags(rng: random.Random, *, allow_recursive: bool, as_filter: bool) -> tuple[list[str], str]:
    primary = ["exact"]
    if allow_recursive:
        primary += ["recursive", "files"]
    if not as_filter:
        primary += ["count", "files", "only"]
    primary += ["invert", "word", "fixed", "extended"]
    choice = rng.choice(primary)
    flags: list[str] = []
    bits: list[str] = []
    if choice == "recursive":
        flags.append("-r")
        bits.append("search recursively")
    elif choice == "count":
        flags.append("-c")
        bits.append("print only a count of matching lines")
    elif choice == "files":
        flags.append("-l")
        bits.append("print only the names of matching files")
    elif choice == "only":
        flags.append("-o")
        bits.append("print only the matching part of each line")
    elif choice == "invert":
        flags.append("-v")
        bits.append("invert the match")
    elif choice == "word":
        flags.append("-w")
        bits.append("match whole words only")
    elif choice == "fixed":
        flags.append("-F")
        bits.append("treat the pattern as a fixed string")
    elif choice == "extended":
        flags.append("-E")
        bits.append("use extended regular expressions")
    else:
        bits.append("match the text exactly")
    if rng.random() < 0.55:
        flags.append("-i")
        bits.append("match case-insensitively")
    if "-c" not in flags and "-l" not in flags and rng.random() < 0.45:
        flags.append("-n")
        bits.append("show line numbers")
    return flags, "and " + " and ".join(bits)


def _grep(
    rng: random.Random,
    source: str | None = None,
    *,
    allow_recursive: bool = True,
    as_filter: bool = False,
    pattern: str | None = None,
) -> tuple[list[str], dict[str, str]]:
    flags, mode = _grep_flags(rng, allow_recursive=allow_recursive and source is not None, as_filter=as_filter)
    if pattern is None:
        if "-E" in flags and rng.random() < 0.5:
            pattern = rng.choice(["ERROR|FATAL", "WARN|WARNING", "404|500", "failed|timeout"])
        else:
            pattern = rng.choice(PATTERNS)
    argv = ["grep", *flags, pattern]
    if source is None:
        target = "standard input"
    elif source in DIRS:
        if "-r" not in flags:
            flags.append("-r")
            argv = ["grep", *flags, pattern]
            if "search recursively" not in mode:
                mode = f"{mode} and search recursively"
        target = f"the directory {source}"
        argv.append(source)
    else:
        target = _file_source(source)
        argv.append(source)
    return argv, {"pattern": pattern, "target": target, "mode": mode}


def _awk(rng: random.Random, source: str | None = None) -> tuple[list[str], dict[str, str]]:
    program, program_phrase = rng.choice(AWK_PROGRAMS)
    sep, sep_phrase = rng.choice(AWK_SEPARATORS)
    argv = ["awk"]
    if sep is not None:
        argv += ["-F", sep]
    argv.append(program)
    if source is None:
        source_phrase = "standard input"
    else:
        argv.append(source)
        source_phrase = _file_source(source)
    return argv, {"program": program_phrase, "source": source_phrase, "separator": sep_phrase}


def _sed(rng: random.Random, source: str | None = None) -> tuple[list[str], dict[str, str]]:
    script, script_desc = rng.choice(SED_SCRIPTS)
    argv = ["sed"]
    if script.endswith("p"):
        argv.append("-n")
    argv += ["-e", script]
    if source is None:
        source_phrase = "standard input"
    else:
        argv.append(source)
        source_phrase = _file_source(source)
    return argv, {"script_desc": script_desc, "source": source_phrase}


def _sort(rng: random.Random, source: str | None = None) -> tuple[list[str], dict[str, str]]:
    styles = [
        (["-n"], "numerically in ascending order"),
        (["-n", "-r"], "numerically in descending order"),
        ([], "in dictionary order"),
        (["-u"], "in dictionary order while dropping duplicate lines"),
        (["-h"], "in human-numeric order"),
        (["-r"], "in reverse dictionary order"),
        (["-f"], "ignoring case"),
        (["-V"], "in version order"),
        (["-n", "-u"], "numerically while dropping duplicate lines"),
        (["-h", "-r"], "in reverse human-numeric order"),
        (["-b"], "ignoring leading blanks"),
        (["-f", "-r"], "in reverse order ignoring case"),
    ]
    flags, how = rng.choice(styles)
    if source is not None and source.endswith(".csv") and rng.random() < 0.45:
        key = rng.choice(["1", "2", "1,1n", "2,2n"])
        flags = ["-t", ",", "-k", key, "-n"]
        how = f"numerically on key {key} using comma as the separator"
    argv = ["sort", *flags]
    if source is None:
        source_phrase = "standard input"
    elif rng.random() < 0.3:
        other = rng.choice([path for path in FILES if path != source])
        argv += [source, other]
        source_phrase = f"the files {source} and {other}"
    else:
        argv.append(source)
        source_phrase = _file_source(source)
    return argv, {"source": source_phrase, "how": how}


def _head(rng: random.Random, source: str | None = None, n: str | None = None) -> tuple[list[str], dict[str, str]]:
    n = n or rng.choice(COUNTS)
    argv = ["head", "-n", n]
    if source is None:
        source_phrase = "standard input"
    else:
        argv.append(source)
        source_phrase = _file_source(source)
    return argv, {"source": source_phrase, "n": n}


def _tail(rng: random.Random, source: str | None = None, *, from_start: bool | None = None) -> tuple[list[str], dict[str, str], str]:
    n = rng.choice(COUNTS)
    start = rng.random() < 0.25 if from_start is None else from_start
    argv = ["tail", "-n", f"+{n}" if start else n]
    if source is None:
        source_phrase = "standard input"
    else:
        argv.append(source)
        source_phrase = _file_source(source)
    kind = "tail_start" if start else "tail_end"
    return argv, {"source": source_phrase, "n": n}, kind


def _wc(rng: random.Random, source: str | None = None, *, two_files: bool = False) -> tuple[list[str], dict[str, str]]:
    flag, metric = rng.choice([("-l", "lines"), ("-w", "words"), ("-c", "bytes"), ("-m", "characters")])
    argv = ["wc", flag]
    if source is None:
        source_phrase = "standard input"
    elif two_files:
        other = rng.choice([path for path in FILES if path != source])
        argv += [source, other]
        source_phrase = f"the files {source} and {other}"
    else:
        argv.append(source)
        source_phrase = _file_source(source)
    return argv, {"source": source_phrase, "metric": metric}


def _chmod(rng: random.Random) -> tuple[list[str], dict[str, str]]:
    mode = rng.choice(MODES)
    recursive = rng.random() < 0.28
    if recursive:
        path = rng.choice(CHMOD_DIRS)
        argv = ["chmod", "-R", mode, path]
        scope = " recursively"
    else:
        path = rng.choice(CHMOD_FILES)
        argv = ["chmod", mode, path]
        scope = ""
    return argv, {"path": path, "mode": mode, "scope": scope}


DU_STYLES = [
    (["-h", "-s"], "as a human-readable total"),
    (["-h"], "as a human-readable listing"),
    (["-h", "-d", "1"], "as a human-readable listing no deeper than 1 level using -d"),
    (["-h", "-d", "2"], "as a human-readable listing no deeper than 2 levels using -d"),
    (["-h", "-d", "3"], "as a human-readable listing no deeper than 3 levels using -d"),
    (["-h", "--max-depth", "1"], "as a human-readable listing no deeper than 1 level using --max-depth"),
    (["-h", "--max-depth", "2"], "as a human-readable listing no deeper than 2 levels using --max-depth"),
    (["-h", "-a"], "including every file, in human-readable form"),
    (["-k", "-s"], "as a total in kibibytes"),
    (["-m", "-s"], "as a total in mebibytes"),
    (["--human-readable", "-s"], "as a human-readable total using the long option"),
    (["-h", "-c", "-s"], "as a human-readable total with a grand total"),
]

DF_FLAGS = [
    (["-h"], "in human-readable form"),
    (["-h", "-T"], "in human-readable form with filesystem types"),
    (["-h", "-i"], "in human-readable form with inode information"),
    (["-h", "-a"], "in human-readable form including dummy filesystems"),
    (["-k"], "in 1K blocks"),
    (["-m"], "in megabytes"),
    (["--human-readable"], "in human-readable form using the long option"),
    (["-P", "-h"], "in portable human-readable form"),
    (["-h", "-T", "-a"], "in human-readable form with filesystem types including dummy filesystems"),
]
DF_PATHS = [None, "/", "/var", "/var/log", "/home", "/home/alice", "/tmp", "/opt", "/opt/app", "/srv", "/mnt/data", "/backup", "/usr"]


def _du_pool() -> list[tuple[list[str], dict[str, str]]]:
    pool = []
    for flags, how in DU_STYLES:
        for path in DIRS:
            pool.append((["du", *flags, path], {"path": path, "how": how}))
    return pool


def _df_pool() -> list[tuple[list[str], dict[str, str]]]:
    pool = []
    for flags, how in DF_FLAGS:
        for path in DF_PATHS:
            if path is None:
                pool.append((["df", *flags], {"target": "all mounted filesystems", "how": how}))
            else:
                pool.append((["df", *flags, path], {"target": f"the filesystem that holds {path}", "how": how}))
    return pool


def _ps_pool() -> list[tuple[list[str], dict[str, str]]]:
    pool: list[tuple[list[str], dict[str, str]]] = [
        (["ps", "aux"], {"what": "all processes using the aux listing"}),
        (["ps", "axu"], {"what": "all processes using the axu listing"}),
        (["ps", "-ef"], {"what": "all processes using the full standard listing"}),
        (["ps", "-e", "-f"], {"what": "all processes using separate -e and -f flags"}),
    ]
    for user in USERS:
        pool.append((["ps", "-u", user], {"what": f"processes owned by {user}"}))
        pool.append((["ps", "-u", user, "-f"], {"what": f"processes owned by {user} in the full listing"}))
        pool.append((["ps", "-ef", "-u", user], {"what": f"processes owned by {user} in the -ef listing"}))
    for pid in PIDS:
        pool.append((["ps", "-p", pid], {"what": f"the process whose pid is {pid}"}))
    for columns, what in PS_COLUMNS:
        pool.append((["ps", "-e", "-o", columns], {"what": what}))
        for user in USERS:
            pool.append((["ps", "-u", user, "-o", columns], {"what": f"{what} owned by {user}"}))
        for pid in PIDS:
            pool.append((["ps", "-p", pid, "-o", columns], {"what": f"{what} for pid {pid}"}))
    return pool


_DU_POOL = _du_pool()
_DF_POOL = _df_pool()
_PS_POOL = _ps_pool()


def _du(rng: random.Random) -> tuple[list[str], dict[str, str]]:
    return rng.choice(_DU_POOL)


def _df(rng: random.Random) -> tuple[list[str], dict[str, str]]:
    return rng.choice(_DF_POOL)


def _ps(rng: random.Random) -> tuple[list[str], dict[str, str]]:
    return rng.choice(_PS_POOL)


def _free_pool() -> list[tuple[list[str], dict[str, str]]]:
    short_units = [
        (["-b"], "in bytes using short flags"),
        (["-k"], "in kibibytes using short flags"),
        (["-m"], "in mebibytes using short flags"),
        (["-g"], "in gibibytes using short flags"),
        (["-h"], "in human-readable units using short flags"),
    ]
    long_units = [
        (["--bytes"], "in bytes using long options"),
        (["--kibi"], "in kibibytes using long options"),
        (["--mebi"], "in mebibytes using long options"),
        (["--gibi"], "in gibibytes using long options"),
        (["--human"], "in human-readable units using long options"),
    ]
    short_extras = [
        ([], ""),
        (["-t"], " and a totals line"),
        (["-w"], " and the wide layout"),
        (["-l"], " and low and high memory"),
        (["-t", "-w"], " with a totals line and the wide layout"),
        (["-t", "-l"], " with a totals line and low and high memory"),
        (["-w", "-l"], " with the wide layout and low and high memory"),
        (["-t", "-w", "-l"], " with a totals line, the wide layout, and low and high memory"),
    ]
    long_extras = [
        ([], ""),
        (["--total"], " and a totals line"),
        (["--wide"], " and the wide layout"),
        (["--lohi"], " and low and high memory"),
        (["--total", "--wide"], " with a totals line and the wide layout"),
        (["--total", "--lohi"], " with a totals line and low and high memory"),
        (["--wide", "--lohi"], " with the wide layout and low and high memory"),
        (["--total", "--wide", "--lohi"], " with a totals line, the wide layout, and low and high memory"),
    ]
    pool = []
    for units, extras in ((short_units, short_extras), (long_units, long_extras)):
        for unit_flags, unit_phrase in units:
            for extra_flags, extra_phrase in extras:
                argv = ["free", *unit_flags, *extra_flags]
                pool.append((argv, {"how": unit_phrase + extra_phrase}))
    return pool


def _single(category: str, kind: str, argv: list[str], slots: dict[str, str], tool: str) -> dict:
    return _pack(category, kind, render_command([argv]), slots, [tool], "single")


def build_ls(rng: random.Random) -> dict:
    argv, slots = _ls(rng)
    return _single("ls", "ls", argv, slots, "ls")


def build_find(rng: random.Random) -> dict:
    argv, slots = _find(rng)
    return _single("find", "find", argv, slots, "find")


def build_grep(rng: random.Random) -> dict:
    source = rng.choice(DIRS) if rng.random() < 0.35 else rng.choice(FILES)
    argv, slots = _grep(rng, source, allow_recursive=source in DIRS, as_filter=False)
    return _single("grep", "grep", argv, slots, "grep")


def build_awk(rng: random.Random) -> dict:
    argv, slots = _awk(rng, rng.choice(FILES))
    return _single("awk", "awk", argv, slots, "awk")


def build_sed(rng: random.Random) -> dict:
    argv, slots = _sed(rng, rng.choice(FILES))
    return _single("sed", "sed", argv, slots, "sed")


def build_sort(rng: random.Random) -> dict:
    path = rng.choice(FILES)
    if rng.random() < 0.4:
        path = rng.choice([item for item in FILES if item.endswith(".csv")] or FILES)
    argv, slots = _sort(rng, path)
    return _single("sort", "sort", argv, slots, "sort")


def build_head(rng: random.Random) -> dict:
    argv, slots = _head(rng, rng.choice(FILES))
    return _single("head", "head", argv, slots, "head")


def build_tail_end(rng: random.Random) -> dict:
    argv, slots, kind = _tail(rng, rng.choice(FILES), from_start=False)
    if kind != "tail_end":
        raise RuntimeError(kind)
    return _single("tail_end", "tail_end", argv, slots, "tail")


def build_tail_start(rng: random.Random) -> dict:
    argv, slots, kind = _tail(rng, rng.choice(FILES), from_start=True)
    if kind != "tail_start":
        raise RuntimeError(kind)
    return _single("tail_start", "tail_start", argv, slots, "tail")


def build_wc(rng: random.Random) -> dict:
    two = rng.random() < 0.3
    argv, slots = _wc(rng, rng.choice(FILES), two_files=two)
    return _single("wc", "wc", argv, slots, "wc")


def build_chmod(rng: random.Random) -> dict:
    argv, slots = _chmod(rng)
    return _single("chmod", "chmod", argv, slots, "chmod")


def build_du(rng: random.Random) -> dict:
    argv, slots = _du(rng)
    return _single("du", "du", argv, slots, "du")


def build_df(rng: random.Random) -> dict:
    argv, slots = _df(rng)
    return _single("df", "df", argv, slots, "df")


def build_ps(rng: random.Random) -> dict:
    argv, slots = _ps(rng)
    return _single("ps", "ps", argv, slots, "ps")


def build_free(rng: random.Random) -> dict:
    argv, slots = rng.choice(_free_pool())
    return _single("free", "free", argv, slots, "free")


def _phrase(kind: str, slots: dict[str, str]) -> str:
    return verb_phrase(kind, slots)


def _pipe(category: str, stages: list[tuple[list[str], str, str]], redirects: list | None = None) -> dict:
    argv_stages = [stage[0] for stage in stages]
    desc = ", then ".join(stage[1] for stage in stages)
    tools: list[str] = []
    for _argv, _phrase, tool in stages:
        if tool not in tools:
            tools.append(tool)
    composition = "pipe_redirect" if redirects else "pipe"
    kind = "redirect" if redirects else "pipe"
    command = render_command(argv_stages, redirects)
    return _pack(category, kind, command, {"desc": desc}, tools, composition)


def build_pipe_ps_grep(rng: random.Random) -> dict:
    ps_argv, ps_slots = _ps(rng)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    return _pipe(
        "pipe_ps_grep",
        [(ps_argv, _phrase("ps", ps_slots), "ps"), (grep_argv, _phrase("grep", grep_slots), "grep")],
    )


def build_pipe_ls_grep(rng: random.Random) -> dict:
    ls_argv, ls_slots = _ls(rng)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    return _pipe(
        "pipe_ls_grep",
        [(ls_argv, _phrase("ls", ls_slots), "ls"), (grep_argv, _phrase("grep", grep_slots), "grep")],
    )


def build_pipe_ls_head(rng: random.Random) -> dict:
    ls_argv, ls_slots = _ls(rng)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe_ls_head",
        [(ls_argv, _phrase("ls", ls_slots), "ls"), (head_argv, _phrase("head", head_slots), "head")],
    )


def build_pipe_ls_awk(rng: random.Random) -> dict:
    ls_argv, ls_slots = _ls(rng)
    awk_argv, awk_slots = _awk(rng, None)
    return _pipe(
        "pipe_ls_awk",
        [(ls_argv, _phrase("ls", ls_slots), "ls"), (awk_argv, _phrase("awk", awk_slots), "awk")],
    )


def build_pipe_ls_wc(rng: random.Random) -> dict:
    ls_argv, ls_slots = _ls(rng)
    wc_argv, wc_slots = _wc(rng, None)
    return _pipe(
        "pipe_ls_wc",
        [(ls_argv, _phrase("ls", ls_slots), "ls"), (wc_argv, _phrase("wc", wc_slots), "wc")],
    )


def build_pipe_find_wc(rng: random.Random) -> dict:
    find_argv, find_slots = _find(rng)
    wc_argv, wc_slots = _wc(rng, None)
    return _pipe(
        "pipe_find_wc",
        [(find_argv, _phrase("find", find_slots), "find"), (wc_argv, _phrase("wc", wc_slots), "wc")],
    )


def build_pipe_find_head(rng: random.Random) -> dict:
    find_argv, find_slots = _find(rng)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe_find_head",
        [(find_argv, _phrase("find", find_slots), "find"), (head_argv, _phrase("head", head_slots), "head")],
    )


def build_pipe_grep_wc(rng: random.Random) -> dict:
    source = rng.choice(FILES)
    grep_argv, grep_slots = _grep(rng, source, allow_recursive=False, as_filter=False)
    wc_argv, wc_slots = _wc(rng, None)
    return _pipe(
        "pipe_grep_wc",
        [(grep_argv, _phrase("grep", grep_slots), "grep"), (wc_argv, _phrase("wc", wc_slots), "wc")],
    )


def build_pipe_grep_head(rng: random.Random) -> dict:
    source = rng.choice(FILES)
    grep_argv, grep_slots = _grep(rng, source, allow_recursive=False, as_filter=True)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe_grep_head",
        [(grep_argv, _phrase("grep", grep_slots), "grep"), (head_argv, _phrase("head", head_slots), "head")],
    )


def build_pipe_grep_sed(rng: random.Random) -> dict:
    source = rng.choice(FILES)
    grep_argv, grep_slots = _grep(rng, source, allow_recursive=False, as_filter=True)
    sed_argv, sed_slots = _sed(rng, None)
    return _pipe(
        "pipe_grep_sed",
        [(grep_argv, _phrase("grep", grep_slots), "grep"), (sed_argv, _phrase("sed", sed_slots), "sed")],
    )


def build_pipe_grep_awk(rng: random.Random) -> dict:
    source = rng.choice(FILES)
    grep_argv, grep_slots = _grep(rng, source, allow_recursive=False, as_filter=True)
    awk_argv, awk_slots = _awk(rng, None)
    return _pipe(
        "pipe_grep_awk",
        [(grep_argv, _phrase("grep", grep_slots), "grep"), (awk_argv, _phrase("awk", awk_slots), "awk")],
    )


def build_pipe_du_sort(rng: random.Random) -> dict:
    du_argv, du_slots = _du(rng)
    sort_argv, sort_slots = _sort(rng, None)
    return _pipe(
        "pipe_du_sort",
        [(du_argv, _phrase("du", du_slots), "du"), (sort_argv, _phrase("sort", sort_slots), "sort")],
    )


def build_pipe_df_grep(rng: random.Random) -> dict:
    df_argv, df_slots = _df(rng)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    return _pipe(
        "pipe_df_grep",
        [(df_argv, _phrase("df", df_slots), "df"), (grep_argv, _phrase("grep", grep_slots), "grep")],
    )


def build_pipe_sort_head(rng: random.Random) -> dict:
    sort_argv, sort_slots = _sort(rng, rng.choice(FILES))
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe_sort_head",
        [(sort_argv, _phrase("sort", sort_slots), "sort"), (head_argv, _phrase("head", head_slots), "head")],
    )


def build_pipe_tail_grep(rng: random.Random) -> dict:
    tail_argv, tail_slots, tail_kind = _tail(rng, rng.choice(FILES), from_start=False)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    return _pipe(
        "pipe_tail_grep",
        [(tail_argv, _phrase(tail_kind, tail_slots), "tail"), (grep_argv, _phrase("grep", grep_slots), "grep")],
    )


def build_pipe_awk_sort(rng: random.Random) -> dict:
    awk_argv, awk_slots = _awk(rng, rng.choice(FILES))
    sort_argv, sort_slots = _sort(rng, None)
    return _pipe(
        "pipe_awk_sort",
        [(awk_argv, _phrase("awk", awk_slots), "awk"), (sort_argv, _phrase("sort", sort_slots), "sort")],
    )


def build_pipe3_ps_grep_head(rng: random.Random) -> dict:
    ps_argv, ps_slots = _ps(rng)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe3_ps_grep_head",
        [
            (ps_argv, _phrase("ps", ps_slots), "ps"),
            (grep_argv, _phrase("grep", grep_slots), "grep"),
            (head_argv, _phrase("head", head_slots), "head"),
        ],
    )


def build_pipe3_find_grep_head(rng: random.Random) -> dict:
    find_argv, find_slots = _find(rng)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe3_find_grep_head",
        [
            (find_argv, _phrase("find", find_slots), "find"),
            (grep_argv, _phrase("grep", grep_slots), "grep"),
            (head_argv, _phrase("head", head_slots), "head"),
        ],
    )


def build_pipe3_grep_sed_head(rng: random.Random) -> dict:
    grep_argv, grep_slots = _grep(rng, rng.choice(FILES), allow_recursive=False, as_filter=True)
    sed_argv, sed_slots = _sed(rng, None)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe3_grep_sed_head",
        [
            (grep_argv, _phrase("grep", grep_slots), "grep"),
            (sed_argv, _phrase("sed", sed_slots), "sed"),
            (head_argv, _phrase("head", head_slots), "head"),
        ],
    )


def build_pipe3_du_sort_tail(rng: random.Random) -> dict:
    du_argv, du_slots = _du(rng)
    sort_argv, sort_slots = _sort(rng, None)
    tail_argv, tail_slots, tail_kind = _tail(rng, None, from_start=False)
    return _pipe(
        "pipe3_du_sort_tail",
        [
            (du_argv, _phrase("du", du_slots), "du"),
            (sort_argv, _phrase("sort", sort_slots), "sort"),
            (tail_argv, _phrase(tail_kind, tail_slots), "tail"),
        ],
    )


def build_pipe3_ls_grep_wc(rng: random.Random) -> dict:
    ls_argv, ls_slots = _ls(rng)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    wc_argv, wc_slots = _wc(rng, None)
    return _pipe(
        "pipe3_ls_grep_wc",
        [
            (ls_argv, _phrase("ls", ls_slots), "ls"),
            (grep_argv, _phrase("grep", grep_slots), "grep"),
            (wc_argv, _phrase("wc", wc_slots), "wc"),
        ],
    )


def build_pipe3_grep_awk_head(rng: random.Random) -> dict:
    grep_argv, grep_slots = _grep(rng, rng.choice(FILES), allow_recursive=False, as_filter=True)
    awk_argv, awk_slots = _awk(rng, None)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe3_grep_awk_head",
        [
            (grep_argv, _phrase("grep", grep_slots), "grep"),
            (awk_argv, _phrase("awk", awk_slots), "awk"),
            (head_argv, _phrase("head", head_slots), "head"),
        ],
    )


def build_pipe3_sort_head_wc(rng: random.Random) -> dict:
    sort_argv, sort_slots = _sort(rng, rng.choice(FILES))
    head_argv, head_slots = _head(rng, None)
    wc_argv, wc_slots = _wc(rng, None)
    return _pipe(
        "pipe3_sort_head_wc",
        [
            (sort_argv, _phrase("sort", sort_slots), "sort"),
            (head_argv, _phrase("head", head_slots), "head"),
            (wc_argv, _phrase("wc", wc_slots), "wc"),
        ],
    )


def build_pipe3_tail_grep_wc(rng: random.Random) -> dict:
    tail_argv, tail_slots, tail_kind = _tail(rng, rng.choice(FILES), from_start=False)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    wc_argv, wc_slots = _wc(rng, None)
    return _pipe(
        "pipe3_tail_grep_wc",
        [
            (tail_argv, _phrase(tail_kind, tail_slots), "tail"),
            (grep_argv, _phrase("grep", grep_slots), "grep"),
            (wc_argv, _phrase("wc", wc_slots), "wc"),
        ],
    )


def build_pipe3_ps_awk_head(rng: random.Random) -> dict:
    ps_argv, ps_slots = _ps(rng)
    awk_argv, awk_slots = _awk(rng, None)
    head_argv, head_slots = _head(rng, None)
    return _pipe(
        "pipe3_ps_awk_head",
        [
            (ps_argv, _phrase("ps", ps_slots), "ps"),
            (awk_argv, _phrase("awk", awk_slots), "awk"),
            (head_argv, _phrase("head", head_slots), "head"),
        ],
    )


def _producer(rng: random.Random, prefer_file: bool = False) -> tuple[list[str], str, str]:
    roll = rng.randrange(8 if not prefer_file else 6)
    if roll == 0:
        argv, slots = _ls(rng)
        return argv, _phrase("ls", slots), "ls"
    if roll == 1:
        argv, slots = _ps(rng)
        return argv, _phrase("ps", slots), "ps"
    if roll == 2:
        argv, slots = _du(rng)
        return argv, _phrase("du", slots), "du"
    if roll == 3:
        argv, slots = _df(rng)
        return argv, _phrase("df", slots), "df"
    if roll == 4 and not prefer_file:
        argv, slots = _find(rng)
        return argv, _phrase("find", slots), "find"
    if roll == 5 and not prefer_file:
        path = rng.choice(FILES)
        argv, slots = _grep(rng, path, allow_recursive=False, as_filter=False)
        return argv, _phrase("grep", slots), "grep"
    path = rng.choice(FILES)
    argv, slots = _head(rng, path)
    return argv, _phrase("head", slots), "head"


def _redirect_record(category: str, stages: list[tuple[list[str], str, str]], op: str, target: str | None, suffix: str) -> dict:
    desc = ", then ".join(stage[1] for stage in stages) + suffix
    redirects = [(len(stages) - 1, op, target)]
    if op == "both":
        redirects = [(len(stages) - 1, ">", target), (len(stages) - 1, "2>&1", None)]
    return _pipe(category, stages, redirects) | {"slots": {"desc": desc}, "kind": "redirect", "composition": "pipe_redirect" if len(stages) > 1 else "redirect"}


def _out_file(rng: random.Random, label: str) -> str:
    return f"/tmp/linuxai-out/{label}-{rng.randrange(16**8):08x}.txt"


def build_redirect_out(rng: random.Random) -> dict:
    argv, phrase, tool = _producer(rng)
    target = _out_file(rng, "out")
    return _redirect_record("redirect_out", [(argv, phrase, tool)], ">", target, f" and write standard output to {target}")


def build_redirect_append(rng: random.Random) -> dict:
    argv, phrase, tool = _producer(rng)
    target = _out_file(rng, "append")
    return _redirect_record("redirect_append", [(argv, phrase, tool)], ">>", target, f" and append standard output to {target}")


def build_redirect_err(rng: random.Random) -> dict:
    argv, phrase, tool = _producer(rng)
    target = _out_file(rng, "err")
    return _redirect_record("redirect_err", [(argv, phrase, tool)], "2>", target, f" and write standard error to {target}")


def build_redirect_both(rng: random.Random) -> dict:
    argv, phrase, tool = _producer(rng)
    target = _out_file(rng, "both")
    return _redirect_record(
        "redirect_both",
        [(argv, phrase, tool)],
        "both",
        target,
        f" and write standard output and standard error to {target}",
    )


def build_redirect_in(rng: random.Random) -> dict:
    path = rng.choice(FILES)
    roll = rng.randrange(6)
    if roll == 0:
        argv, slots = _grep(rng, None, allow_recursive=False, as_filter=True)
        phrase, tool, kind = _phrase("grep", slots), "grep", "grep"
    elif roll == 1:
        argv, slots = _awk(rng, None)
        phrase, tool, kind = _phrase("awk", slots), "awk", "awk"
    elif roll == 2:
        argv, slots = _sed(rng, None)
        phrase, tool, kind = _phrase("sed", slots), "sed", "sed"
    elif roll == 3:
        argv, slots = _sort(rng, None)
        phrase, tool, kind = _phrase("sort", slots), "sort", "sort"
    elif roll == 4:
        argv, slots = _head(rng, None)
        phrase, tool, kind = _phrase("head", slots), "head", "head"
    else:
        argv, slots = _wc(rng, None)
        phrase, tool, kind = _phrase("wc", slots), "wc", "wc"
    del kind
    return _redirect_record("redirect_in", [(argv, phrase, tool)], "<", path, f" and read standard input from {path}")


def build_redirect_pipe(rng: random.Random) -> dict:
    left_argv, left_phrase, left_tool = _producer(rng, prefer_file=False)
    grep_argv, grep_slots = _grep(rng, None, allow_recursive=False, as_filter=True)
    target = _out_file(rng, "pipe")
    stages = [
        (left_argv, left_phrase, left_tool),
        (grep_argv, _phrase("grep", grep_slots), "grep"),
    ]
    return _redirect_record(
        "redirect_pipe",
        stages,
        ">",
        target,
        f" and write standard output to {target}",
    )


BUILDERS = {
    "ls": build_ls,
    "find": build_find,
    "grep": build_grep,
    "awk": build_awk,
    "sed": build_sed,
    "sort": build_sort,
    "head": build_head,
    "tail_end": build_tail_end,
    "tail_start": build_tail_start,
    "wc": build_wc,
    "chmod": build_chmod,
    "du": build_du,
    "df": build_df,
    "ps": build_ps,
    "free": build_free,
    "pipe_ps_grep": build_pipe_ps_grep,
    "pipe_ls_grep": build_pipe_ls_grep,
    "pipe_ls_head": build_pipe_ls_head,
    "pipe_ls_awk": build_pipe_ls_awk,
    "pipe_find_wc": build_pipe_find_wc,
    "pipe_find_head": build_pipe_find_head,
    "pipe_grep_wc": build_pipe_grep_wc,
    "pipe_grep_head": build_pipe_grep_head,
    "pipe_grep_sed": build_pipe_grep_sed,
    "pipe_grep_awk": build_pipe_grep_awk,
    "pipe_du_sort": build_pipe_du_sort,
    "pipe_df_grep": build_pipe_df_grep,
    "pipe_sort_head": build_pipe_sort_head,
    "pipe_tail_grep": build_pipe_tail_grep,
    "pipe_awk_sort": build_pipe_awk_sort,
    "pipe_ls_wc": build_pipe_ls_wc,
    "pipe3_ps_grep_head": build_pipe3_ps_grep_head,
    "pipe3_find_grep_head": build_pipe3_find_grep_head,
    "pipe3_grep_sed_head": build_pipe3_grep_sed_head,
    "pipe3_du_sort_tail": build_pipe3_du_sort_tail,
    "pipe3_ls_grep_wc": build_pipe3_ls_grep_wc,
    "pipe3_grep_awk_head": build_pipe3_grep_awk_head,
    "pipe3_sort_head_wc": build_pipe3_sort_head_wc,
    "pipe3_tail_grep_wc": build_pipe3_tail_grep_wc,
    "pipe3_ps_awk_head": build_pipe3_ps_awk_head,
    "redirect_out": build_redirect_out,
    "redirect_append": build_redirect_append,
    "redirect_in": build_redirect_in,
    "redirect_err": build_redirect_err,
    "redirect_both": build_redirect_both,
    "redirect_pipe": build_redirect_pipe,
}
