import random

from linuxai.builders import BUILDERS
from linuxai.validate import render_command, validate_command


def test_accepts_representative_commands():
    samples = [
        "ls -l -a -h /var/log",
        "find /var/log -type f -name '*.log'",
        "grep -n -i ERROR /var/log/syslog",
        "awk -F , '{print $1}' /tmp/data.csv",
        "sed -n -e 1,20p /var/log/syslog",
        "sort -n -r /tmp/data.csv",
        "head -n 20 /var/log/syslog",
        "tail -n +10 /var/log/syslog",
        "wc -l /var/log/syslog",
        "chmod 755 /home/alice/bin/deploy.sh",
        "chmod -R 755 /home/alice/projects",
        "du -h -s /var/log",
        "df -h -T /var",
        "ps aux",
        "ps -ef",
        "ps -u alice -o pid,user,cmd",
        "free -h",
        "ps aux | grep -i nginx | head -n 20",
        "du -h /var | sort -h | tail -n 10",
        "grep -n ERROR /var/log/syslog > /tmp/linuxai-out/errors.txt",
        "ls -l /var > /tmp/linuxai-out/listing.txt 2>&1",
        "grep -i ERROR < /etc/passwd",
    ]
    for command in samples:
        ok, reason = validate_command(command)
        assert ok, f"{command}: {reason}"


def test_rejects_unsafe_or_unknown_commands():
    samples = [
        "rm -rf /",
        "sudo ls",
        "ls | | grep foo",
        "grep $(whoami)",
        "echo hello",
        "chmod abc /home/alice/bin/deploy.sh",
        "chmod 755 /etc/passwd",
        "ls > /etc/passwd",
        "find /tmp -delete",
        "find /tmp -exec rm {} ;",
        "sed -i s/a/b/ notes.txt",
        "ps aux; rm -rf /",
        "grep foo file && true",
    ]
    for command in samples:
        ok, _reason = validate_command(command)
        assert not ok, command


def test_render_roundtrip_matches_validator():
    command = render_command(
        [["ps", "aux"], ["grep", "-i", "ERROR|FATAL"], ["head", "-n", "20"]],
        [(2, ">", "/tmp/linuxai-out/procs.txt"), (2, "2>&1", None)],
    )
    ok, reason = validate_command(command)
    assert ok, reason
    assert "2>&1" in command
    assert "/tmp/linuxai-out/procs.txt" in command


def test_every_builder_emits_valid_commands():
    rng = random.Random(0)
    for name, builder in BUILDERS.items():
        for _ in range(3):
            item = builder(rng)
            ok, reason = validate_command(item["command"])
            assert ok, f"{name}: {item['command']} ({reason})"
            assert item["tools"]
            assert item["slots"]
