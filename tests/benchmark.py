"""Run from the project root after make. Measure the complete MPI job."""
import csv
import os
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

launcher = shlex.split(os.environ.get("MPIEXEC", "mpiexec"))
periods = [513, 256, 128, 64]


def measure(period):
    with TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp) / "checkpoints"
        cmd = launcher + ["-n", "6", "./gauss", "512", "4", str(period), str(path)]
        start = perf_counter()
        output = subprocess.check_output(cmd, timeout=180, text=True)
        elapsed = perf_counter() - start
        files = list(path.glob("*.bin"))
        if len(files) != 512 // period:
            raise RuntimeError("Unexpected checkpoint count")
        solution = next(line for line in output.splitlines() if line.startswith("X "))
        return elapsed, solution


if __name__ == "__main__":
    _, reference = measure(513)
    rows = []
    for i in range(5):
        shift = i % len(periods)
        for k in periods[shift:] + periods[:shift]:
            seconds, x = measure(k)
            if x != reference:
                raise RuntimeError("Solution differs from reference")
            rows.append([i + 1, k, 512 // k, round(seconds * 1000, 3)])
            print(*rows[-1], flush=True)

    with open("results/benchmark.csv", "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["run", "period", "checkpoints", "elapsed_ms"])
        writer.writerows(rows)
