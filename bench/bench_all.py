#!/usr/bin/env python3
"""Comprehensive benchmark suite for tar.gz (gzip -6), zip, zstd, and lpgz.

Covers:
  1. All 7 core corpus files in bench/corpus/
  2. Deterministic size-sweep slices (4KB .. 4MB) in bench/corpus_sizes/
  3. Folder archiving/extraction on bench/corpus/sample_folder/

Measures compression ratio (%), compress speed (MB/s), decompress speed (MB/s),
and 100% SHA-256 bit-exact round-trip verification for lpgz.
"""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path("/Users/wsb/lp-gz")
CORPUS_DIR = ROOT_DIR / "bench" / "corpus"
SIZES_DIR = ROOT_DIR / "bench" / "corpus_sizes"
DEFAULT_LPGZ_BIN = ROOT_DIR / "cli" / "lpgz"
DEFAULT_MODEL = ROOT_DIR / "models" / "neon_slm.bin"

CORE_FILES = [
    "code.src",
    "docs.md",
    "telemetry.json",
    "arm64.bin",
    "image.ppm",
    "random.bin",
    "large_mixed.bin",
]

SIZE_SPECS = [
    ("size_4KB.bin", 4 * 1024),
    ("size_16KB.bin", 16 * 1024),
    ("size_64KB.bin", 64 * 1024),
    ("size_256KB.bin", 256 * 1024),
    ("size_1MB.bin", 1024 * 1024),
    ("size_4MB.bin", 4 * 1024 * 1024),
]

# Proportional tail-slice weights across the 5 structured corpus files.
# Using tail slices ensures deterministic, unseen mixed-type data with zero
# repetition up to 4MB (image.ppm is 786,447 B, 10% of 4MB is 419,432 B).
SLICE_SOURCES = [
    ("code.src", 0.25),
    ("docs.md", 0.20),
    ("telemetry.json", 0.25),
    ("arm64.bin", 0.20),
    ("image.ppm", 0.10),
]


def ensure_corpus_sizes(force: bool = False) -> None:
    """Create deterministic size-sweep files in bench/corpus_sizes/."""
    SIZES_DIR.mkdir(parents=True, exist_ok=True)
    need_build = force or any(
        not (SIZES_DIR / name).exists() or (SIZES_DIR / name).stat().st_size != size
        for name, size in SIZE_SPECS
    )
    if not need_build:
        return

    sources = {}
    for src_name, _ in SLICE_SOURCES:
        p = CORPUS_DIR / src_name
        if not p.exists():
            raise FileNotFoundError(f"Missing source corpus file: {p}")
        sources[src_name] = p.read_bytes()

    for out_name, target_size in SIZE_SPECS:
        buf = bytearray()
        remaining = target_size
        for idx, (src_name, weight) in enumerate(SLICE_SOURCES):
            data = sources[src_name]
            if idx == len(SLICE_SOURCES) - 1:
                take = remaining
            else:
                take = int(target_size * weight)
                remaining -= take
            if take > len(data):
                raise ValueError(f"Slice {take} exceeds {src_name} length {len(data)}")
            buf.extend(data[-take:])
        assert len(buf) == target_size, f"{out_name}: expected {target_size}, got {len(buf)}"
        (SIZES_DIR / out_name).write_bytes(bytes(buf))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_manifest_sha256(root: Path) -> dict:
    """Return {relative_posix_path: sha256_hex} for all regular files under root."""
    manifest = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            rel = p.relative_to(root).as_posix()
            manifest[rel] = sha256_file(p)
    return manifest


def raw_size_of(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def fmt_size(n: int) -> str:
    if n >= 1024 * 1024:
        return f"{n / (1024 * 1024):6.2f}MB"
    if n >= 1024:
        return f"{n / 1024:6.1f}KB"
    return f"{n:7d}B"


def run_timed(cmd, cwd=None, env=None) -> float:
    t0 = time.perf_counter()
    subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return time.perf_counter() - t0


def bench_targz(src: Path, is_dir: bool, raw_bytes: int, runs: int) -> dict:
    env = {**os.environ, "GZIP": "-6"}
    c_times, d_times = [], []
    comp_size = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        arc = td / f"{src.name}.tar.gz"
        for i in range(runs):
            if arc.exists():
                arc.unlink()
            dt_c = run_timed(["tar", "-czf", str(arc), "-C", str(src.parent), src.name], env=env)
            comp_size = arc.stat().st_size
            out_dir = td / f"ext_{i}"
            out_dir.mkdir()
            dt_d = run_timed(["tar", "-xzf", str(arc), "-C", str(out_dir)], env=env)
            c_times.append(dt_c)
            d_times.append(dt_d)
    tc = statistics.median(c_times)
    td_ = statistics.median(d_times)
    return {
        "comp_bytes": comp_size,
        "ratio_pct": (comp_size / raw_bytes) * 100.0 if raw_bytes else 0.0,
        "comp_mbs": (raw_bytes / 1e6) / tc if tc > 0 else 0.0,
        "decomp_mbs": (raw_bytes / 1e6) / td_ if td_ > 0 else 0.0,
        "comp_s": tc,
        "decomp_s": td_,
    }


def bench_zip(src: Path, is_dir: bool, raw_bytes: int, runs: int) -> dict:
    c_times, d_times = [], []
    comp_size = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        arc = td / f"{src.name}.zip"
        for i in range(runs):
            if arc.exists():
                arc.unlink()
            if is_dir:
                cmd_c = ["zip", "-q", "-r", str(arc), src.name]
            else:
                cmd_c = ["zip", "-q", str(arc), src.name]
            dt_c = run_timed(cmd_c, cwd=str(src.parent))
            comp_size = arc.stat().st_size
            out_dir = td / f"ext_{i}"
            out_dir.mkdir()
            dt_d = run_timed(["unzip", "-q", "-o", str(arc), "-d", str(out_dir)])
            c_times.append(dt_c)
            d_times.append(dt_d)
    tc = statistics.median(c_times)
    td_ = statistics.median(d_times)
    return {
        "comp_bytes": comp_size,
        "ratio_pct": (comp_size / raw_bytes) * 100.0 if raw_bytes else 0.0,
        "comp_mbs": (raw_bytes / 1e6) / tc if tc > 0 else 0.0,
        "decomp_mbs": (raw_bytes / 1e6) / td_ if td_ > 0 else 0.0,
        "comp_s": tc,
        "decomp_s": td_,
    }


def bench_zstd(src: Path, is_dir: bool, raw_bytes: int, runs: int) -> dict:
    c_times, d_times = [], []
    comp_size = 0
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for i in range(runs):
            if is_dir:
                arc = td / f"{src.name}_{i}.tar.zst"
                dt_c = run_timed(["tar", "--zstd", "-cf", str(arc), "-C", str(src.parent), src.name])
                comp_size = arc.stat().st_size
                out_dir = td / f"ext_{i}"
                out_dir.mkdir()
                dt_d = run_timed(["tar", "--zstd", "-xf", str(arc), "-C", str(out_dir)])
            else:
                arc = td / f"{src.name}_{i}.zst"
                dec = td / f"{src.name}_{i}.dec"
                dt_c = run_timed(["zstd", "-q", "-f", str(src), "-o", str(arc)])
                comp_size = arc.stat().st_size
                dt_d = run_timed(["zstd", "-q", "-f", "-d", str(arc), "-o", str(dec)])
            c_times.append(dt_c)
            d_times.append(dt_d)
    tc = statistics.median(c_times)
    td_ = statistics.median(d_times)
    return {
        "comp_bytes": comp_size,
        "ratio_pct": (comp_size / raw_bytes) * 100.0 if raw_bytes else 0.0,
        "comp_mbs": (raw_bytes / 1e6) / tc if tc > 0 else 0.0,
        "decomp_mbs": (raw_bytes / 1e6) / td_ if td_ > 0 else 0.0,
        "comp_s": tc,
        "decomp_s": td_,
    }


def bench_lpgz(
    src: Path,
    is_dir: bool,
    raw_bytes: int,
    runs: int,
    lpgz_bin: Path,
    model_path: Path,
) -> dict:
    c_times, d_times = [], []
    comp_size = 0
    sha_ok = False

    if is_dir:
        expected_manifest = dir_manifest_sha256(src)
    else:
        expected_sha = sha256_file(src)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        arc = td / f"{src.name}.lp.gz"
        for i in range(runs):
            if arc.exists():
                arc.unlink()
            cmd_c = [str(lpgz_bin), "compress", str(src), "-o", str(arc), "-m", str(model_path)]
            dt_c = run_timed(cmd_c, cwd=str(ROOT_DIR))
            comp_size = arc.stat().st_size
            out_dir = td / f"ext_{i}"
            out_dir.mkdir()
            cmd_d = [str(lpgz_bin), "decompress", str(arc), "-d", str(out_dir), "-m", str(model_path)]
            dt_d = run_timed(cmd_d, cwd=str(ROOT_DIR))
            c_times.append(dt_c)
            d_times.append(dt_d)

            if i == runs - 1:
                if is_dir:
                    got_manifest = dir_manifest_sha256(out_dir)
                    if got_manifest != expected_manifest and (out_dir / src.name).is_dir():
                        got_manifest = dir_manifest_sha256(out_dir / src.name)
                    sha_ok = got_manifest == expected_manifest
                else:
                    out_file = out_dir / src.name
                    sha_ok = out_file.is_file() and (sha256_file(out_file) == expected_sha)

    tc = statistics.median(c_times)
    td_ = statistics.median(d_times)
    return {
        "comp_bytes": comp_size,
        "ratio_pct": (comp_size / raw_bytes) * 100.0 if raw_bytes else 0.0,
        "comp_mbs": (raw_bytes / 1e6) / tc if tc > 0 else 0.0,
        "decomp_mbs": (raw_bytes / 1e6) / td_ if td_ > 0 else 0.0,
        "comp_s": tc,
        "decomp_s": td_,
        "sha256_ok": sha_ok,
    }


def print_section(title: str, rows: list, include_lpgz: bool) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Target':18s} {'Raw':>8s} | "
        f"{'tar.gz%':>7s} {'C MB/s':>7s} {'D MB/s':>7s} | "
        f"{'zip%':>7s} {'C MB/s':>7s} {'D MB/s':>7s} | "
        f"{'zstd%':>7s} {'C MB/s':>7s} {'D MB/s':>7s}"
    )
    if include_lpgz:
        hdr += f" | {'lpgz%':>7s} {'C MB/s':>7s} {'D MB/s':>7s} {'SHA256':>6s}"
    print(hdr)
    print("-" * len(hdr))

    tot_raw = 0
    tot = {k: {"comp": 0, "tc": 0.0, "td": 0.0} for k in ("tar.gz", "zip", "zstd", "lpgz")}
    all_sha_ok = True

    for row in rows:
        raw = row["raw_bytes"]
        tot_raw += raw
        tg = row["tar.gz"]
        zp = row["zip"]
        zs = row["zstd"]
        for k, d in (("tar.gz", tg), ("zip", zp), ("zstd", zs)):
            tot[k]["comp"] += d["comp_bytes"]
            tot[k]["tc"] += d["comp_s"]
            tot[k]["td"] += d["decomp_s"]

        line = (
            f"{row['name']:18s} {fmt_size(raw):>8s} | "
            f"{tg['ratio_pct']:6.2f}% {tg['comp_mbs']:7.1f} {tg['decomp_mbs']:7.1f} | "
            f"{zp['ratio_pct']:6.2f}% {zp['comp_mbs']:7.1f} {zp['decomp_mbs']:7.1f} | "
            f"{zs['ratio_pct']:6.2f}% {zs['comp_mbs']:7.1f} {zs['decomp_mbs']:7.1f}"
        )
        if include_lpgz:
            lp = row["lpgz"]
            tot["lpgz"]["comp"] += lp["comp_bytes"]
            tot["lpgz"]["tc"] += lp["comp_s"]
            tot["lpgz"]["td"] += lp["decomp_s"]
            ok = lp["sha256_ok"]
            if not ok:
                all_sha_ok = False
            line += (
                f" | {lp['ratio_pct']:6.2f}% {lp['comp_mbs']:7.1f} {lp['decomp_mbs']:7.1f} "
                f"{'PASS' if ok else 'FAIL':>6s}"
            )
        print(line)

    if len(rows) > 1:
        print("-" * len(hdr))
        sline = f"{'TOTAL / AGG':18s} {fmt_size(tot_raw):>8s}"
        for k in ("tar.gz", "zip", "zstd"):
            r = (tot[k]["comp"] / tot_raw) * 100.0 if tot_raw else 0.0
            cm = (tot_raw / 1e6) / tot[k]["tc"] if tot[k]["tc"] > 0 else 0.0
            dm = (tot_raw / 1e6) / tot[k]["td"] if tot[k]["td"] > 0 else 0.0
            sline += f" | {r:6.2f}% {cm:7.1f} {dm:7.1f}"
        if include_lpgz:
            r = (tot["lpgz"]["comp"] / tot_raw) * 100.0 if tot_raw else 0.0
            cm = (tot_raw / 1e6) / tot["lpgz"]["tc"] if tot["lpgz"]["tc"] > 0 else 0.0
            dm = (tot_raw / 1e6) / tot["lpgz"]["td"] if tot["lpgz"]["td"] > 0 else 0.0
            sline += f" | {r:6.2f}% {cm:7.1f} {dm:7.1f} {'PASS' if all_sha_ok else 'FAIL':>6s}"
        print(sline)


def run_targets(targets, include_lpgz: bool, runs: int, lpgz_bin: Path, model_path: Path) -> list:
    results = []
    for name, path, is_dir in targets:
        raw = raw_size_of(path)
        entry = {
            "name": name,
            "path": str(path),
            "is_dir": is_dir,
            "raw_bytes": raw,
            "tar.gz": bench_targz(path, is_dir, raw, runs),
            "zip": bench_zip(path, is_dir, raw, runs),
            "zstd": bench_zstd(path, is_dir, raw, runs),
        }
        if include_lpgz:
            entry["lpgz"] = bench_lpgz(path, is_dir, raw, runs, lpgz_bin, model_path)
        results.append(entry)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark tar.gz, zip, zstd, and lpgz across corpus, sizes, and folders.")
    parser.add_argument("--baselines-only", action="store_true", help="Run only tar.gz, zip, and zstd baselines (skip lpgz).")
    parser.add_argument("--lpgz", action="store_true", help="Explicitly include lpgz benchmark (enabled by default when cli/lpgz exists).")
    parser.add_argument("--lpgz-bin", type=Path, default=DEFAULT_LPGZ_BIN, help="Path to lpgz CLI binary.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to lpgz model binary.")
    parser.add_argument("--runs", type=int, default=1, help="Number of timed runs per codec/target (median reported).")
    parser.add_argument("--rebuild-sizes", action="store_true", help="Regenerate bench/corpus_sizes/ files.")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON results.")
    args = parser.parse_args()

    ensure_corpus_sizes(force=args.rebuild_sizes)

    if args.baselines_only:
        include_lpgz = False
    elif args.lpgz:
        if not args.lpgz_bin.exists():
            print(f"ERROR: --lpgz requested but binary not found: {args.lpgz_bin}", file=sys.stderr)
            return 2
        include_lpgz = True
    else:
        include_lpgz = args.lpgz_bin.exists()

    core_targets = [(fn, CORPUS_DIR / fn, False) for fn in CORE_FILES]
    size_targets = [(fn, SIZES_DIR / fn, False) for fn, _ in SIZE_SPECS]
    folder_targets = [("sample_folder/", CORPUS_DIR / "sample_folder", True)]

    core_res = run_targets(core_targets, include_lpgz, args.runs, args.lpgz_bin, args.model)
    size_res = run_targets(size_targets, include_lpgz, args.runs, args.lpgz_bin, args.model)
    folder_res = run_targets(folder_targets, include_lpgz, args.runs, args.lpgz_bin, args.model)

    print_section("Core Corpus Files (bench/corpus/)", core_res, include_lpgz)
    print_section("Size Sweep (bench/corpus_sizes/)", size_res, include_lpgz)
    print_section("Folder Archive (bench/corpus/sample_folder/)", folder_res, include_lpgz)

    all_rows = core_res + size_res + folder_res
    if args.json:
        args.json.write_text(json.dumps({
            "core_corpus": core_res,
            "size_sweep": size_res,
            "folder": folder_res,
        }, indent=2))

    if include_lpgz:
        failed = [r["name"] for r in all_rows if not r["lpgz"]["sha256_ok"]]
        if failed:
            print(f"\nERROR: SHA-256 verification FAILED for: {', '.join(failed)}", file=sys.stderr)
            return 1
        print("\nSHA-256 round-trip verification: 100% PASS across all targets.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
