#!/usr/bin/env python3
"""Benchmark baseline tar.gz (gzip -6), zip, and zstd on the corpus."""
import os
import subprocess
import tempfile
import time
from pathlib import Path

CORPUS_DIR = Path("/Users/wsb/lp-gz/bench/corpus")
FILES = ["code.src", "docs.md", "telemetry.json", "arm64.bin", "image.ppm", "random.bin", "large_mixed.bin"]


def bench_cmd(cmd, out_path):
    if out_path.exists():
        out_path.unlink()
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    dt = time.perf_counter() - t0
    size = out_path.stat().st_size
    return size, dt


def main():
    print(f"{'File':18s} {'Raw MB':>7s} | {'tar.gz':>8s} {'MB/s':>7s} | {'zip':>8s} {'MB/s':>7s} | {'zstd':>8s} {'MB/s':>7s}")
    print("-" * 86)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for fn in FILES:
            src = CORPUS_DIR / fn
            raw = src.stat().st_size
            raw_mb = raw / 1e6

            tgz = td / f"{fn}.tar.gz"
            s_tgz, t_tgz = bench_cmd(["tar", "-czf", str(tgz), "-C", str(CORPUS_DIR), fn], tgz)

            zp = td / f"{fn}.zip"
            s_zp, t_zp = bench_cmd(["zip", "-q", str(zp), str(src)], zp)

            zs = td / f"{fn}.zst"
            s_zs, t_zs = bench_cmd(["zstd", "-q", "-f", str(src), "-o", str(zs)], zs)

            print(
                f"{fn:18s} {raw_mb:7.2f} | "
                f"{s_tgz/raw*100:7.2f}% {raw_mb/t_tgz:7.1f} | "
                f"{s_zp/raw*100:7.2f}% {raw_mb/t_zp:7.1f} | "
                f"{s_zs/raw*100:7.2f}% {raw_mb/t_zs:7.1f}"
            )


if __name__ == "__main__":
    main()
