"""Semantics-preserving augmentation. Original JSONL files are not modified."""

from __future__ import annotations

import hashlib
import re

from linuxai.validate import validate_command

HEX = re.compile(r"[0-9a-f]{8}")
NUMBER = re.compile(r"(?<![\w./-])(\d+)(?![\w./-])")


def _mapping(text: str, salt: str) -> dict[str, str]:
    found = {}
    for match in HEX.findall(text):
        if match not in found:
            digest = hashlib.sha256(f"{salt}:{match}".encode("utf-8")).hexdigest()[:8]
            found[match] = digest if digest != match else digest[::-1]
    return found


def substitute_hashes(instruction: str, command: str, salt: str) -> tuple[str, str] | None:
    shared = [token for token in HEX.findall(command) if token in instruction]
    if not shared:
        return None
    mapping = {token: _mapping(command, salt)[token] for token in shared}
    new_instruction = instruction
    new_command = command
    for old, new in mapping.items():
        new_instruction = new_instruction.replace(old, new)
        new_command = new_command.replace(old, new)
    if new_command == command or not validate_command(new_command)[0]:
        return None
    return new_instruction, new_command


def _replace_token(text: str, old: str, new: str) -> str:
    return " ".join(new if token == old else token for token in text.split())


def substitute_number(instruction: str, command: str) -> tuple[str, str] | None:
    for match in NUMBER.finditer(command):
        value = match.group(1)
        if value not in instruction.split() or value not in command.split():
            continue
        if len(value) > 4 or value.startswith("0"):
            continue
        replacement = str(int(value) - 1) if int(value) > 1 else "2"
        if replacement == value:
            continue
        new_command = _replace_token(command, value, replacement)
        new_instruction = _replace_token(instruction, value, replacement)
        if new_instruction == instruction or new_command == command:
            continue
        if validate_command(new_command)[0]:
            return new_instruction, new_command
    return None


def paraphrase(instruction: str) -> str | None:
    """A wording that is not one of the existing train or held-out frames."""
    if instruction.startswith("Please ") and instruction.endswith("."):
        return "Would you please " + instruction[len("Please ") : -1] + "?"
    if instruction.startswith("Can you ") and instruction.endswith("?"):
        return "Would you please " + instruction[len("Can you ") : -1] + "?"
    return None


def augment_row(row: dict, salt: str) -> list[dict]:
    """Return labeled copies. The input row is not changed."""
    produced = []
    hashed = substitute_hashes(row["instruction"], row["command"], salt)
    numbered = substitute_number(row["instruction"], row["command"])
    wording = paraphrase(row["instruction"])
    variants = []
    if hashed is not None:
        variants.append(("hash", hashed[0], hashed[1]))
    if numbered is not None:
        variants.append(("number", numbered[0], numbered[1]))
    if wording is not None:
        variants.append(("paraphrase", wording, row["command"]))
    for kind, instruction, command in variants:
        if not validate_command(command)[0]:
            continue
        copy = dict(row)
        copy["id"] = hashlib.sha256(f"{row['id']}:{kind}:{salt}".encode("utf-8")).hexdigest()[:16]
        copy["instruction"] = instruction
        copy["command"] = command
        copy["command_original"] = command
        copy["parent_id"] = row["id"]
        copy["source"] = "augmented_v1"
        copy["origin"] = "synthetic_augmented"
        copy["synthetic"] = True
        copy["augmentation"] = kind
        copy["augmentation_version"] = "v1"
        copy["split"] = row.get("split", "train")
        produced.append(copy)
    return produced
