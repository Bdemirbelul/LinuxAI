# Generation diagnosis

The Sprint 3 checkpoint `checkpoints/sprint3_full/best.pt` was scored on 64 validation rows from `data/val.jsonl`. The frozen test set was not read. Source: `metrics/sprint4_generation_diagnosis.json`.

## Train and inference agree

| Check | Result |
| --- | ---: |
| Manual forward versus module forward, max absolute logit difference | 0 |
| BOS-only decode versus teacher-forced position 0, max absolute difference | 0 |
| First content-token accuracy, manual, module, and BOS-only | 0.375 |

The encoder input is the instruction wrapped as BOS, content, EOS. The decoder input during training is that same wrapping with the last token removed, and the label is the sequence shifted one token to the left. Greedy decoding starts from BOS and reads the last logit, which is the same position as the first label. Padding keys are blocked. The causal mask blocks future decoder keys. EOS is present in every greedy decode of this sample, so the loop is terminating.

## Where the commands go wrong

Teacher-forced token accuracy on these 64 rows is 0.541. The first generated token, which is the command name, is correct for 0.375 of the rows. Given a gold prefix of two tokens, the next token is correct for 0.938. Given four gold tokens, it falls to 0.406. Greedy command-name accuracy is 0.375, the same as the first-token accuracy, and greedy exact match is 0. Adjacent repeated tokens appear in 0.562 of the greedy strings. The predicted command names collapse toward `grep` (36), `find` (11), `ls` (9), and `chmod` (8).

The model is not applying a different mask at inference time. It often chooses the wrong command name from BOS, and the later tokens then condition on that mistake. Positions that look accurate under teacher forcing are conditioned on the gold prefix.

## Retrieval baseline

On 200 validation instructions, the nearest training instruction by token Jaccard has mean overlap 0.761 and the same command name 0.995 of the time. v0.1 and v2 keep every paraphrase of a command in one split, so the exact command string does not leak. The instructions still share the template wording, and the command name is determined by that wording. Command-name accuracy is therefore an easy score for a nearest-instruction baseline and a weak measure of whether a generated command is the right command. Exact match remains the score that requires the flags, arguments, and paths.
