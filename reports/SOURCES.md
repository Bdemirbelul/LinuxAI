# Sources and licenses

## NL2Bash

Repository: https://github.com/TellinaTool/nl2bash

The repository code is GPL-3.0. The dataset directory `data/bash` is separately MIT, dated in the repository as 24 April 2020. The MIT text downloaded with the corpus is `data/sources/nl2bash/LICENSE`.

Paper: Xi Victoria Lin, Chenglong Wang, Luke Zettlemoyer, and Michael D. Ernst. NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System. LREC 2018.

Downloaded `all.nl` has 12607 lines, sha256 `1db0c529c350b463919624550b8f5882a97c42ad5051c7d49fbc496bc4e8b770`. `all.cm` has the same line count, sha256 `3a72eaced7fa14a0938354cefc42b2dcafb2d47297102f1279086e18c3abe57e`. Unique raw pairs: 12607. The paper's collected total is stated as 12,609. This build reports the downloaded line count.

The official train, dev, and test files are not committed in the repository. They are produced by `data/scripts/filter_data.py` and `data/scripts/split_data.py` with random seed 100. This build loaded the filtered split published through the Hugging Face dataset `jiacheng-ye/nl2bash`, which downloads `https://www.dropbox.com/s/wy7uahzbir7lrq1/nl2bash.zip?dl=1`.

Loaded pairs: train 8090, dev 609, test 606. Pairs absent from the raw parallel files: 0.

On the raw split strings, unique commands are train 6400, dev 599, test 601. The repository README's published unique-command cells for train and dev are 6400 and 599. Unique raw instruction strings are train 7463, dev 560, test 556. The paper's unique-NL cells use a normalized description and are not reused here.

Raw command overlap: train_dev 0, train_test 0, dev_test 13. Raw instruction overlap: train_dev 9, train_test 11, dev_test 0. After whitespace normalization, unique commands are train 6384, dev 599, test 601, and command overlap is train_dev 5, train_test 6, dev_test 13. Instruction overlap after that normalization is train_dev 9, train_test 11, dev_test 0.

v2 train excludes every normalized command and instruction from the official dev and test files, including pairs the safety checks rejected. Dev and test still share the command strings measured above; those pairs stay in their original academic splits.

## Tellina

Repository: https://github.com/TellinaTool/tellina

Tellina is the web application. Its `.gitmodules` points `tellina_learning_module` at https://github.com/TellinaTool/tellina_learning_module, pinned at commit `2942dbdb1b0910200f1f6c50ce493a03be15ad79`. The GitHub API for that repository name returns repository id 50688806, which is `TellinaTool/nl2bash`. The pinned commit is on that same repository. There is no second command corpus to import.

Independent Tellina examples imported: 0.

## tldr pages

Repository: https://github.com/tldr-pages/tldr

Page text is CC-BY-4.0. Attribution belongs to the tldr-pages contributors: https://github.com/tldr-pages/tldr/blob/main/LICENSE.md. The `pages/common` and `pages/linux` trees were sparse-checked out. Placeholder tokens such as `{{path/to/file}}` and `{{[-a|--all]}}` were replaced with concrete paths, patterns, numbers, or the first flag alternative. The original placeholder string is kept in `command_original`. Pages that still had an unresolved placeholder were rejected and counted.

## GNU manuals

Option names used by the checker come from:

- GNU coreutils 9.5 `doc/coreutils.texi`, downloaded from https://raw.githubusercontent.com/coreutils/coreutils/v9.5/doc/coreutils.texi
- findutils `doc/find.texi`, grep `doc/grep.texi`, and sed `doc/sed.texi`, downloaded from the Distrotech GitHub mirrors of those GNU manuals after git.savannah.gnu.org did not respond

The manual prose is not copied into the dataset. The coreutils manual is used to accept or reject flags. `awk`, `ps`, and `free` are accepted when they already pass the project grammar in `linuxai/validate.py`. Commands outside the loaded manuals and that grammar are rejected as unsupported.

Parsed flag counts: chmod 21, find 93, grep 87, head 14, ls 86, sed 30, sort 55, xargs 34.

Manual licenses remain with the GNU projects. This repository stores the texinfo sources under `data/sources/` so the option tables can be rebuilt.
