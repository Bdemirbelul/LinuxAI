from linuxai.augment import augment_row, paraphrase, substitute_hashes
from linuxai.pointer import mix_copy
import torch


def test_hash_substitution_keeps_the_instruction_and_command_aligned():
    row = {
        "id": "abc",
        "instruction": "Append output to /tmp/linuxai-out/append-cd043537.txt",
        "command": "df -h /var/log >> /tmp/linuxai-out/append-cd043537.txt",
        "split": "train",
        "source": "synthetic_v0.1",
    }
    variants = augment_row(row, "v1")
    hashed = next(item for item in variants if item["augmentation"] == "hash")
    assert hashed["instruction"] != row["instruction"]
    assert hashed["command"] != row["command"]
    assert hashed["instruction"].rsplit("-", 1)[-1] == hashed["command"].rsplit("-", 1)[-1]
    assert hashed["synthetic"] is True
    assert hashed["source"] == "augmented_v1"
    assert row["command"].endswith("cd043537.txt")


def test_paraphrase_keeps_the_command():
    text = paraphrase("Please show the files.")
    assert text == "Would you please show the files?"


def test_pointer_copies_the_attended_source_token():
    vocab = torch.zeros(1, 6)
    vocab[0, 1] = 8.0
    source = torch.tensor([[4, 2]])
    attention = torch.tensor([[0.0, 1.0]])
    mixed = mix_copy(vocab, source, attention, torch.tensor([[0.0]]))
    assert int(mixed.argmax()) == 2


def test_substitute_hashes_rejects_a_command_without_a_shared_token():
    assert substitute_hashes("list /tmp", "ls /var", "v1") is None
