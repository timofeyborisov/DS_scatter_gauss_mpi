"""Run from the project root. MPIEXEC may include launcher options."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

launcher = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
results = Path("results")
results.mkdir(exist_ok=True)


def run(name, processes, *args):
    cmd = launcher + ["-n", str(processes)] + list(map(str, args))
    out = subprocess.check_output(cmd, text=True, timeout=180)
    (results / (name + ".txt")).write_text(out)
    print(name, "completed", flush=True)
    return out


def scatter(order, expected):
    out = run(order, 16, "./scatter", order)
    assert f"time={expected} check=OK" in out
    ends = {0: 0}
    ports = {}
    for line in out.splitlines():
        if line.startswith("block "):
            i, a, b = map(int, re.findall(r"-?\d+", line))
            assert a == b == 17 * i - 75
        if not line.startswith("edge "):
            continue
        r, d, size, t, finish = map(int, re.findall(r"\d+", line))
        assert d not in ends and (d == r + 4 or (d == r + 1 and d % 4))
        assert t == ports.get(r, ends[r]) and finish == t + 100 + size
        assert size == 4 * (4 - d % 4 if d % 4 else 16 - d)
        ends[d] = ports[r] = finish
    assert len(ends) == 16 and max(ends.values()) == expected
    assert out.count("block ") == 16


def gauss(name, path, starts, *args, workers=4, period=8):
    out = run(name, 6, "./gauss", 37, workers, period, path, *args)
    assert list(map(int, re.findall(r"start=(\d+)", out))) == starts
    x = re.search(r"^X (.*)$", out, re.M).group(1).split()
    assert len(x) == 37 and float(re.search(r"residual=(\S+)", out).group(1)) < 1e-12
    return x


if __name__ == "__main__":
    scatter("down", 720)
    scatter("right", 1056)
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        base = Path(tmp)
        reference = gauss("reference", base / "ref", [0], workers=6, period=38)
        for name, starts, failures in [
            ("normal", [0], []), ("early", [0, 0], [3]),
            ("late", [0, 8], [13]), ("twice", [0, 8, 24], [13, 27]),
            ("boundary", [0, 8], [8]), ("same_slot", [0, 0, 8], [3, 9])
        ]:
            assert gauss(name, base / name, starts, *failures) == reference
        path = base / "normal"
        assert gauss("resume", path, [32], "--resume") == reference
        with (path / "step-00032.bin").open("r+b") as f:
            f.seek(64)
            byte = f.read(1)[0]
            f.seek(64)
            f.write(bytes([byte ^ 1]))
        assert gauss("corrupt", path, [24], "--resume") == reference
    print("All checks passed")
