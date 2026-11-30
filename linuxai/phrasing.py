"""Instruction templates.

Train and held-out phrasings are disjoint. Every template for a kind fills the
same slots, so a paraphrase cannot drop an argument that changes the command.
"""

from __future__ import annotations

import string

FRAMES = {
    "train": [
        "{desc}",
        "Please {desc}.",
        "I want to {desc}.",
        "Help me {desc}.",
        "Can you {desc}?",
        "Write a command to {desc}.",
        "Show me how to {desc}.",
        "I need to {desc}.",
    ],
    "heldout": [
        "What should I run to {desc}?",
        "Turn this into a shell command: {desc}.",
        "Could you produce the Linux command that will {desc}?",
        "Give me a one-liner so I can {desc}.",
    ],
}

# kind -> slot names and desc verb-phrases. {desc} is filled by these, then wrapped in a frame.
DESC = {
    "ls": {
        "slots": ["path", "style"],
        "train": [
            "list {path} as {style}",
            "display the contents of {path} as {style}",
            "show what is inside {path} using {style}",
            "print {path} with {style}",
        ],
        "heldout": [
            "enumerate entries in {path} rendered as {style}",
            "get a directory readout of {path} in the form of {style}",
        ],
    },
    "find": {
        "slots": ["path", "criteria"],
        "train": [
            "find {criteria} under {path}",
            "search {path} for {criteria}",
            "locate {criteria} in {path}",
            "look through {path} and report {criteria}",
        ],
        "heldout": [
            "scan {path} and return {criteria}",
            "track down {criteria} stored beneath {path}",
        ],
    },
    "grep": {
        "slots": ["pattern", "target", "mode"],
        "train": [
            "search {target} for {pattern} {mode}",
            "grep {target} for the text {pattern} {mode}",
            "find lines matching {pattern} in {target} {mode}",
            "look for {pattern} inside {target} {mode}",
        ],
        "heldout": [
            "scan {target} for occurrences of {pattern} {mode}",
            "filter {target} down to lines that mention {pattern} {mode}",
        ],
    },
    "awk": {
        "slots": ["program", "source", "separator"],
        "train": [
            "run awk on {source} {separator} to {program}",
            "use awk {separator} on {source} to {program}",
            "process {source} with awk {separator} and {program}",
            "from {source} use awk {separator} to {program}",
        ],
        "heldout": [
            "apply an awk program to {source} {separator} in order to {program}",
            "transform {source} using awk {separator} so it can {program}",
        ],
    },
    "sed": {
        "slots": ["script_desc", "source"],
        "train": [
            "use sed on {source} to {script_desc}",
            "run sed against {source} to {script_desc}",
            "transform {source} with sed to {script_desc}",
            "apply sed to {source} to {script_desc}",
        ],
        "heldout": [
            "perform a sed transformation on {source} to {script_desc}",
            "rewrite {source} via sed in order to {script_desc}",
        ],
    },
    "sort": {
        "slots": ["source", "how"],
        "train": [
            "sort {source} {how}",
            "order the lines of {source} {how}",
            "arrange {source} {how}",
            "produce a sorted version of {source} {how}",
        ],
        "heldout": [
            "reorder {source} {how}",
            "rank the rows in {source} {how}",
        ],
    },
    "head": {
        "slots": ["source", "n"],
        "train": [
            "show the first {n} lines of {source}",
            "print the top {n} lines from {source}",
            "display the first {n} lines in {source}",
            "output only the first {n} lines of {source}",
        ],
        "heldout": [
            "return the opening {n} lines of {source}",
            "keep just the first {n} lines from {source}",
        ],
    },
    "tail_end": {
        "slots": ["source", "n"],
        "train": [
            "show the last {n} lines of {source}",
            "print the final {n} lines from {source}",
            "display the last {n} lines in {source}",
            "output the trailing {n} lines of {source}",
        ],
        "heldout": [
            "return the closing {n} lines of {source}",
            "keep just the last {n} lines from {source}",
        ],
    },
    "tail_start": {
        "slots": ["source", "n"],
        "train": [
            "show {source} starting at line {n}",
            "print {source} from line {n} through the end",
            "display every line of {source} beginning at line {n}",
            "output {source} from line {n} onward",
        ],
        "heldout": [
            "return the remainder of {source} beginning with line {n}",
            "keep {source} from line {n} to the end of the file",
        ],
    },
    "wc": {
        "slots": ["source", "metric"],
        "train": [
            "count the number of {metric} in {source}",
            "measure the number of {metric} in {source}",
            "report how many {metric} are in {source}",
            "calculate how many {metric} {source} contains",
        ],
        "heldout": [
            "tally how many {metric} occur in {source}",
            "determine the total number of {metric} in {source}",
        ],
    },
    "chmod": {
        "slots": ["path", "mode", "scope"],
        "train": [
            "set permissions of {path} to {mode}{scope}",
            "change the mode of {path} to {mode}{scope}",
            "update {path} so its permission bits are {mode}{scope}",
            "apply mode {mode} to {path}{scope}",
        ],
        "heldout": [
            "alter the permission bits on {path} to {mode}{scope}",
            "make the mode of {path} equal {mode}{scope}",
        ],
    },
    "du": {
        "slots": ["path", "how"],
        "train": [
            "report disk usage of {path} {how}",
            "measure how much space {path} uses {how}",
            "show the disk usage for {path} {how}",
            "calculate disk usage under {path} {how}",
        ],
        "heldout": [
            "estimate the space consumed by {path} {how}",
            "check storage used by {path} {how}",
        ],
    },
    "df": {
        "slots": ["target", "how"],
        "train": [
            "show filesystem disk space for {target} {how}",
            "report free disk space on {target} {how}",
            "display mount usage for {target} {how}",
            "check available disk space for {target} {how}",
        ],
        "heldout": [
            "inspect filesystem capacity for {target} {how}",
            "look up disk free space for {target} {how}",
        ],
    },
    "ps": {
        "slots": ["what"],
        "train": [
            "list {what}",
            "show {what}",
            "display {what}",
            "print {what}",
        ],
        "heldout": [
            "enumerate {what}",
            "query the system for {what}",
        ],
    },
    "free": {
        "slots": ["how"],
        "train": [
            "show memory usage {how}",
            "display free and used memory {how}",
            "report RAM and swap usage {how}",
            "print memory statistics {how}",
        ],
        "heldout": [
            "inspect system memory {how}",
            "check how much memory is free {how}",
        ],
    },
}


def _placeholders(template: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(template) if name}


def check_templates() -> None:
    frame_train = set(FRAMES["train"])
    frame_hold = set(FRAMES["heldout"])
    if frame_train & frame_hold:
        raise AssertionError("held-out frames overlap train frames")
    if len(FRAMES["train"]) < 8 or len(FRAMES["heldout"]) < 4:
        raise AssertionError("not enough frames")
    for template in FRAMES["train"] + FRAMES["heldout"]:
        if _placeholders(template) != {"desc"}:
            raise AssertionError(f"frame must only use desc: {template}")
    for kind, spec in DESC.items():
        required = set(spec["slots"])
        if set(spec["train"]) & set(spec["heldout"]):
            raise AssertionError(f"{kind} held-out templates overlap train")
        if len(spec["train"]) < 4 or len(spec["heldout"]) < 2:
            raise AssertionError(f"{kind} is missing templates")
        for bank in ("train", "heldout"):
            for template in spec[bank]:
                names = _placeholders(template)
                if names != required:
                    raise AssertionError(f"{kind} {bank} template {template!r} uses {names}, expected {required}")


def verb_phrase(kind: str, slots: dict[str, str]) -> str:
    return " ".join(DESC[kind]["train"][0].format(**slots).split())


check_templates()
