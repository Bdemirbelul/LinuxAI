"""Write the dataset card, audit, source notes, and Sprint 2B recommendation."""

from __future__ import annotations

from pathlib import Path


def write_documents(root: Path, manifest: dict) -> None:
    audit = manifest["v0_audit"]
    (root / "DATASET_CARD.md").write_text(_card(manifest), encoding="utf-8")
    report_dir = root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "DATASET_AUDIT.md").write_text(_audit(manifest, audit), encoding="utf-8")
    (report_dir / "SOURCES.md").write_text(_sources(manifest), encoding="utf-8")
    (report_dir / "sprint2b_training.md").write_text(_training(manifest), encoding="utf-8")


def _card(manifest: dict) -> str:
    counts = manifest["counts"]
    lines = [
        "# Dataset card — LinuxAI v2",
        "",
        "Version: v2. Built for Sprint 2A. No model training was run to produce this dataset.",
        "",
        "Each trainable row maps one natural-language instruction to one shell command. Provenance is stored on the row. `verification` is `automatic` for every retained row, and `manually_verified` is false. The checks parse shell text. They do not execute it.",
        "",
        "## Splits",
        "",
        "| Split | File | Examples |",
        "| --- | --- | ---: |",
    ]
    for name, count in manifest["split_counts"].items():
        lines.append(f"| {name} | `data/v2/{name}.jsonl` | {count} |")
    lines.extend([
        "",
        "`frozen_v0.1_test.jsonl` is a byte copy of `data/test.jsonl`. The original train, validation, test, manifest, checkpoints, and Sprint 1 metrics were left in place.",
        "",
        "## Counts",
        "",
        "| Stage | Count |",
        "| --- | ---: |",
        f"| NL2Bash raw parallel lines downloaded | {counts['nl2bash_raw_lines']} |",
        f"| NL2Bash official split pairs loaded | {counts['nl2bash_split_loaded']} |",
        f"| NL2Bash pairs missing from the raw corpus | {counts['nl2bash_missing_from_raw']} |",
        f"| Tellina examples imported as an independent source | {counts['tellina_independent']} |",
        f"| tldr pages read | {counts['tldr_pages']} |",
        f"| tldr examples parsed | {counts['tldr_examples_parsed']} |",
        f"| Synthetic v0.1 train and validation examples considered | {counts['synthetic_v0_considered']} |",
        f"| Synthetic v2 examples generated | {counts['synthetic_v2_generated']} |",
        f"| Candidates sent to validation | {counts['candidates']} |",
        f"| Rejected | {counts['rejected']} |",
        f"| Retained in train, validation, NL2Bash dev, and NL2Bash test | {counts['retained']} |",
        "",
        "## Languages and commands",
        "",
        "Instructions are English. Commands are single-line shell pipelines, redirects, or conditional chains whose utilities are covered by the GNU manuals loaded for this build, or by the project's closed grammar. Destructive utilities, in-place `sed`, `find -delete`, `find -exec`, and writes under system prefixes are rejected.",
        "",
        "## License",
        "",
        "See `reports/SOURCES.md`. NL2Bash `data/bash` is MIT. tldr page text is CC-BY-4.0 and must stay attributed. The synthetic rows are project-generated.",
        "",
        "Training is not part of this dataset build. The recommended Sprint 2B setup is `reports/sprint2b_training.md`.",
        "",
    ])
    return "\n".join(lines)


def _audit(manifest: dict, audit: dict) -> str:
    evaluation = audit["evaluation"]
    familiar = evaluation.get("familiar_miss") or {}
    heldout = evaluation.get("heldout_miss") or {}
    lines = [
        "# Dataset audit",
        "",
        "## v0.1 generator",
        "",
        "The frozen 20,000-example set is produced by:",
        "",
    ]
    for path in audit["generator"]:
        lines.append(f"- `{path}`")
    lines.extend([
        "",
        "`linuxai/generate.py` draws unique commands from `linuxai/builders.py` with seed 42 until each category quota is full. The quotas sum to 5,000 commands. `split_groups` then shuffles within each category with seed 43 and assigns 80/10/10, so every paraphrase of a command stays in one split. `expand_examples` writes four instructions per command with seed 44. Train and validation use the eight training frames in `linuxai/phrasing.py`. The test split uses two of those frames and two of the four held-out frames. Pipe and redirect instructions vary only the frame; the verb phrase is already composed by the builder.",
        "",
        "Every generated command is passed through `linuxai/validate.py` before it is written. The validator parses a closed tool list. It does not execute the command.",
        "",
        "## Measured v0.1 inventory",
        "",
        f"- Examples: {audit['examples']}",
        f"- Unique commands: {audit['unique_commands']}",
        f"- Unique instruction strings: {audit['unique_instructions']}",
        f"- Exact duplicate instruction/command pairs: {audit['duplicate_pairs']}",
        f"- Instruction strings used more than once: {audit['duplicate_instructions']}",
        f"- Paraphrase group sizes: {audit['paraphrase_sizes']}",
        f"- Framing templates in code: {audit['frame_templates']} ({audit['train_frames']} train, {audit['heldout_frames']} held out)",
        f"- Description templates in code: {audit['description_templates']} across {audit['description_kinds']} kinds",
        f"- Command skeletons after replacing paths and numbers: {audit['command_skeletons']}",
        f"- Skeletons shared by more than one command: {audit['skeletons_with_multiple_commands']}",
        f"- Largest skeleton group: {audit['largest_skeleton']} commands",
        "",
        "Compositions: " + ", ".join(f"{name} {count}" for name, count in sorted(audit["compositions"].items())) + ".",
        "",
        "Category counts, in examples:",
        "",
        "| Category | Examples |",
        "| --- | ---: |",
    ])
    for name, count in sorted(audit["categories"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {name} | {count} |")
    lines.extend([
        "",
        "Split sizes:",
        "",
        "| Split | Examples | Unique commands |",
        "| --- | ---: | ---: |",
    ])
    for name in ("train", "val", "test"):
        lines.append(f"| {name} | {audit['split_examples'][name]} | {audit['split_commands'][name]} |")
    lines.extend([
        "",
        "Command overlap across splits: "
        + ", ".join(f"{name} {value}" for name, value in audit["command_overlap"].items())
        + ". Instruction overlap: "
        + ", ".join(f"{name} {value}" for name, value in audit["instruction_overlap"].items())
        + ". Group overlap: "
        + ", ".join(f"{name} {value}" for name, value in audit["group_overlap"].items())
        + ".",
        "",
        f"Held-out frame prefixes occur in train {audit['heldout_frame_examples'].get('train', 0)} times, validation {audit['heldout_frame_examples'].get('val', 0)} times, and test {audit['heldout_frame_examples'].get('test', 0)} times.",
        "",
        f"Distinct `head`/`tail` counts in train: {audit['head_tail_numbers']['train']}.",
        f"Redirect basenames under `/tmp/linuxai-out/`: train {audit['redirect_names']['train']}, validation {audit['redirect_names']['val']}, test {audit['redirect_names']['test']}. Test names also present in train: {audit['redirect_names_shared_with_train']['test']}.",
        "",
        "## Why familiar phrasing beats held-out phrasing",
        "",
        f"Sprint 1 evaluation on the frozen test set scored exact match {evaluation['exact_match']} ({evaluation['exact_match_count']} of {evaluation['examples']}). Familiar frames scored {evaluation['familiar_instruction_exact_match']} on {evaluation['familiar_instruction_examples']} examples. Held-out frames scored {evaluation['held_out_instruction_exact_match']} on {evaluation['held_out_instruction_examples']} examples. Syntax-valid generations were {evaluation['syntax_valid']}.",
        "",
        "The held-out frames are a disjoint list from the training frames, and the count above shows those prefixes are absent from train and validation. The test set therefore asks for wrappers the model never observed. A held-out sample from `metrics/eval.json` is:",
        "",
        f"- Instruction: {heldout.get('instruction')}",
        f"- Target: `{heldout.get('target')}`",
        f"- Prediction: `{heldout.get('prediction')}`",
        "",
        "A familiar-frame miss in the same file keeps the utility and drops the count:",
        "",
        f"- Instruction: {familiar.get('instruction')}",
        f"- Target: `{familiar.get('target')}`",
        f"- Prediction: `{familiar.get('prediction')}`",
        "",
        f"The train `head`/`tail` counts listed above are the counts the generator samples. The familiar miss predicts another value from that set. Redirect targets are random eight-digit hex names. Test redirect basenames that also occur in train: {audit['redirect_names_shared_with_train']['test']} of {audit['redirect_names']['test']}.",
        "",
        "The command split itself does not leak: the overlap counts for commands, instructions, and group ids are zero. The remaining generalization failures come from the small template inventory, the small numeric argument inventory, and unseen path tokens.",
        "",
        "## v2 build",
        "",
        f"Candidates: {manifest['counts']['candidates']}. Rejected: {manifest['counts']['rejected']}. Retained: {manifest['counts']['retained']}.",
        "",
        "Rejection buckets:",
        "",
        "| Reason | Examples |",
        "| --- | ---: |",
    ])
    for reason, count in sorted(manifest["rejection_buckets"].items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {reason} | {count} |")
    lines.extend([
        "",
        "Retained rows by source and split:",
        "",
        "| Source | Split | Examples |",
        "| --- | --- | ---: |",
    ])
    for source, splits in sorted(manifest["retained_by_source_and_split"].items()):
        for split, count in sorted(splits.items()):
            lines.append(f"| {source} | {split} | {count} |")
    token = manifest["token_lengths"]
    lines.extend([
        "",
        "Token lengths use the existing v0.1 byte-level tokenizer and count content tokens, without the begin and end markers.",
        "",
        "| Field | Rows | p50 | p90 | p99 | max | Over 126 content tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name, stats in token.items():
        lines.append(
            f"| {name} | {stats['rows']} | {stats['p50']} | {stats['p90']} | {stats['p99']} | {stats['max']} | {stats['over_126']} |"
        )
    lines.extend([
        "",
        "Charts:",
        "",
    ])
    for chart in manifest["charts"]:
        lines.append(f"- `{chart}`")
    lines.append("")
    return "\n".join(lines)


def _sources(manifest: dict) -> str:
    nl = manifest["nl2bash"]
    tellina = manifest["tellina"]
    return "\n".join([
        "# Sources and licenses",
        "",
        "## NL2Bash",
        "",
        "Repository: https://github.com/TellinaTool/nl2bash",
        "",
        "The repository code is GPL-3.0. The dataset directory `data/bash` is separately MIT, dated in the repository as 24 April 2020. The MIT text downloaded with the corpus is `data/sources/nl2bash/LICENSE`.",
        "",
        "Paper: Xi Victoria Lin, Chenglong Wang, Luke Zettlemoyer, and Michael D. Ernst. NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System. LREC 2018.",
        "",
        f"Downloaded `all.nl` has {nl['raw_lines']} lines, sha256 `{nl['raw_nl_sha256']}`. `all.cm` has the same line count, sha256 `{nl['raw_cm_sha256']}`. Unique raw pairs: {nl['raw_unique_pairs']}. The paper's collected total is stated as 12,609. This build reports the downloaded line count.",
        "",
        "The official train, dev, and test files are not committed in the repository. They are produced by `data/scripts/filter_data.py` and `data/scripts/split_data.py` with random seed 100. This build loaded the filtered split published through the Hugging Face dataset `jiacheng-ye/nl2bash`, which downloads `https://www.dropbox.com/s/wy7uahzbir7lrq1/nl2bash.zip?dl=1`.",
        "",
        f"Loaded pairs: train {nl['split_counts'].get('train')}, dev {nl['split_counts'].get('dev')}, test {nl['split_counts'].get('test')}. Pairs absent from the raw parallel files: {nl['pairs_missing_from_raw_corpus']}.",
        "",
        "On the raw split strings, unique commands are train "
        + f"{nl['raw_unique_command']['train']}, dev {nl['raw_unique_command']['dev']}, test {nl['raw_unique_command']['test']}. "
        + "The repository README's published unique-command cells for train and dev are 6400 and 599. Unique raw instruction strings are train "
        + f"{nl['raw_unique_nl']['train']}, dev {nl['raw_unique_nl']['dev']}, test {nl['raw_unique_nl']['test']}. "
        + "The paper's unique-NL cells use a normalized description and are not reused here.",
        "",
        "Raw command overlap: "
        + ", ".join(f"{name} {value}" for name, value in nl["raw_command_overlap"].items())
        + ". Raw instruction overlap: "
        + ", ".join(f"{name} {value}" for name, value in nl["raw_instruction_overlap"].items())
        + ". After whitespace normalization, unique commands are train "
        + f"{nl['unique_command']['train']}, dev {nl['unique_command']['dev']}, test {nl['unique_command']['test']}, "
        + "and command overlap is "
        + ", ".join(f"{name} {value}" for name, value in nl["command_overlap"].items())
        + ". Instruction overlap after that normalization is "
        + ", ".join(f"{name} {value}" for name, value in nl["instruction_overlap"].items())
        + ".",
        "",
        "v2 train excludes every normalized command and instruction from the official dev and test files, including pairs the safety checks rejected. Dev and test still share the command strings measured above; those pairs stay in their original academic splits.",
        "",
        "## Tellina",
        "",
        "Repository: https://github.com/TellinaTool/tellina",
        "",
        "Tellina is the web application. Its `.gitmodules` points `tellina_learning_module` at https://github.com/TellinaTool/tellina_learning_module, pinned at commit `2942dbdb1b0910200f1f6c50ce493a03be15ad79`. The GitHub API for that repository name returns repository id 50688806, which is `TellinaTool/nl2bash`. The pinned commit is on that same repository. There is no second command corpus to import.",
        "",
        f"Independent Tellina examples imported: {tellina['independent_examples_imported']}.",
        "",
        "## tldr pages",
        "",
        "Repository: https://github.com/tldr-pages/tldr",
        "",
        "Page text is CC-BY-4.0. Attribution belongs to the tldr-pages contributors: https://github.com/tldr-pages/tldr/blob/main/LICENSE.md. The `pages/common` and `pages/linux` trees were sparse-checked out. Placeholder tokens such as `{{path/to/file}}` and `{{[-a|--all]}}` were replaced with concrete paths, patterns, numbers, or the first flag alternative. The original placeholder string is kept in `command_original`. Pages that still had an unresolved placeholder were rejected and counted.",
        "",
        "## GNU manuals",
        "",
        "Option names used by the checker come from:",
        "",
        "- GNU coreutils 9.5 `doc/coreutils.texi`, downloaded from https://raw.githubusercontent.com/coreutils/coreutils/v9.5/doc/coreutils.texi",
        "- findutils `doc/find.texi`, grep `doc/grep.texi`, and sed `doc/sed.texi`, downloaded from the Distrotech GitHub mirrors of those GNU manuals after git.savannah.gnu.org did not respond",
        "",
        "The manual prose is not copied into the dataset. The coreutils manual is used to accept or reject flags. `awk`, `ps`, and `free` are accepted when they already pass the project grammar in `linuxai/validate.py`. Commands outside the loaded manuals and that grammar are rejected as unsupported.",
        "",
        "Parsed flag counts: " + ", ".join(f"{name} {count}" for name, count in manifest["option_flags"].items()) + ".",
        "",
        "Manual licenses remain with the GNU projects. This repository stores the texinfo sources under `data/sources/` so the option tables can be rebuilt.",
        "",
    ])


def _training(manifest: dict) -> str:
    token = manifest["token_lengths"]
    p99 = max(stats["p99"] for stats in token.values()) if token else 126
    max_len = manifest["recommended_max_len"]
    return "\n".join([
        "# Sprint 2B training recommendation",
        "",
        "This file is a recommendation. Sprint 2A did not launch training, and the existing checkpoints were not overwritten.",
        "",
        "Train on `data/v2/train.jsonl` only. Use `data/v2/val.jsonl` for early stopping. Report four evaluations separately:",
        "",
        "- `data/v2/val.jsonl`",
        "- `data/v2/frozen_v0.1_test.jsonl`",
        "- `data/v2/nl2bash_dev.jsonl`",
        "- `data/v2/nl2bash_test.jsonl`",
        "",
        "Retrain the byte-level tokenizer on `data/v2/train.jsonl` only, with the same special tokens, vocabulary size 4096, and minimum frequency 2. Do not resume `checkpoints/best.pt` or `checkpoints/last.pt`. Those weights are tied to the v0.1 vocabulary of 1,949 tokens.",
        "",
        "Keep the Sprint 1 architecture: d_model 256, 8 heads, 4 encoder layers, 4 decoder layers, feed-forward 1024, dropout 0.1, GELU, shared embeddings, sinusoidal positions, and no square-root embedding scale. Keep AdamW at 0.0003, gradient clipping at 1.0, cross-entropy with padding ignored, bfloat16 when the GPU supports it, batch size 64 with the existing out-of-memory reduction, and early stopping after 5 epochs. Thirty epochs is a sufficient cap because early stopping already ends the run.",
        "",
        f"The v0.1 tokenizer's 99th percentile content length across the measured v2 fields is {p99}. Recommended `max_len` is {max_len}, which leaves room for the begin and end markers. Raise it only if a retrained tokenizer still places the 99th percentile above that budget.",
        "",
        "Do not execute generated commands on the Windows host. Do not start this run until the dataset is approved.",
        "",
    ])
