#!/usr/bin/env python3
"""Build a diverse, reproducible benchmark corpus from real files on this machine + synthetic raw media."""
import os
import struct
import random
import math
import shutil
from pathlib import Path

CORPUS_DIR = Path("/Users/wsb/lp-gz/bench/corpus")
CORPUS_DIR.mkdir(parents=True, exist_ok=True)


def collect_files(roots, exts, max_bytes, out_path):
    buf = bytearray()
    for root in roots:
        if not os.path.exists(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in (".git", "node_modules", ".venv", "__pycache__", "target", "dist", "build")]
            for fn in sorted(filenames):
                if any(fn.endswith(e) for e in exts):
                    p = os.path.join(dirpath, fn)
                    try:
                        data = open(p, "rb").read()
                        if data:
                            buf.extend(data)
                            buf.append(10)
                            if len(buf) >= max_bytes:
                                out_path.write_bytes(bytes(buf[:max_bytes]))
                                return len(buf[:max_bytes])
                    except OSError:
                        pass
    out_path.write_bytes(bytes(buf))
    return len(buf)


def build_raw_image(out_path, width=512, height=512):
    """Uncompressed 24-bit PPM image with realistic smooth gradients, shapes, and texture."""
    header = f"P6\n{width} {height}\n255\n".encode("ascii")
    pixels = bytearray(width * height * 3)
    rng = random.Random(42)
    idx = 0
    for y in range(height):
        for x in range(width):
            r = int(128 + 80 * math.sin(x * 0.02) * math.cos(y * 0.02) + rng.randint(-3, 3))
            g = int(128 + 70 * math.cos((x + y) * 0.015) + rng.randint(-3, 3))
            b = int(100 + 100 * (y / height) + rng.randint(-3, 3))
            if (x - 256) ** 2 + (y - 256) ** 2 < 100 ** 2:
                r, g, b = 220, 60, 40
            pixels[idx] = max(0, min(255, r))
            pixels[idx + 1] = max(0, min(255, g))
            pixels[idx + 2] = max(0, min(255, b))
            idx += 3
    out_path.write_bytes(header + bytes(pixels))
    return len(header) + len(pixels)


def build_structured_json(out_path, target_bytes=2_000_000):
    """Realistic structured JSON log/telemetry records."""
    rng = random.Random(123)
    services = ["auth-api", "billing-worker", "search-indexer", "edge-proxy", "ml-inference", "storage-node"]
    levels = ["INFO", "INFO", "INFO", "WARN", "DEBUG", "ERROR"]
    paths = ["/v1/users/profile", "/v1/orders/create", "/v1/search/query", "/healthz", "/v2/metrics/ingest", "/v1/models/predict"]
    regions = ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"]
    buf = bytearray(b"[\n")
    ts = 1767225600
    i = 0
    while len(buf) < target_bytes:
        ts += rng.randint(0, 3)
        rec = (
            f'  {{"id":{i},"ts":{ts},"svc":"{rng.choice(services)}","lvl":"{rng.choice(levels)}",'
            f'"region":"{rng.choice(regions)}","path":"{rng.choice(paths)}",'
            f'"status":{rng.choice([200,200,200,201,204,400,404,500])},'
            f'"latency_ms":{round(rng.uniform(1.2, 240.0), 2)},"bytes":{rng.randint(128, 65536)}}},\n'
        )
        buf.extend(rec.encode("utf-8"))
        i += 1
    buf[-2:] = b"\n]\n"
    out_path.write_bytes(bytes(buf))
    return len(buf)


def build_macho_binary(out_path, max_bytes=2_000_000):
    """Real ARM64 Mach-O executable binary bytes from local system binaries."""
    candidates = [
        "/opt/homebrew/bin/zstd",
        "/usr/bin/git",
        "/usr/bin/tar",
        "/usr/bin/curl",
        "/usr/bin/sqlite3",
    ]
    buf = bytearray()
    for p in candidates:
        if os.path.exists(p):
            try:
                buf.extend(open(p, "rb").read())
                if len(buf) >= max_bytes:
                    break
            except OSError:
                pass
    out_path.write_bytes(bytes(buf[:max_bytes]))
    return len(buf[:max_bytes])


def build_random_incompressible(out_path, n_bytes=512_000):
    rng = random.Random(999)
    out_path.write_bytes(rng.randbytes(n_bytes))
    return n_bytes


def main():
    stats = {}
    stats["code.src"] = collect_files(
        ["/Users/wsb/lp-work", "/opt/homebrew/Cellar/python@3.15/3.15.3/Frameworks/Python.framework/Versions/3.15/lib/python3.15"],
        [".py", ".ts", ".tsx", ".js", ".rs", ".c", ".h"],
        2_000_000,
        CORPUS_DIR / "code.src",
    )
    stats["docs.md"] = collect_files(
        ["/Users/wsb/lp-work", "/opt/homebrew/Cellar"],
        [".md", ".txt", ".rst"],
        1_500_000,
        CORPUS_DIR / "docs.md",
    )
    stats["telemetry.json"] = build_structured_json(CORPUS_DIR / "telemetry.json", 2_000_000)
    stats["arm64.bin"] = build_macho_binary(CORPUS_DIR / "arm64.bin", 2_000_000)
    stats["image.ppm"] = build_raw_image(CORPUS_DIR / "image.ppm", 512, 512)
    stats["random.bin"] = build_random_incompressible(CORPUS_DIR / "random.bin", 512_000)

    # Also build a 16MB mixed large file (concatenated + varied) for throughput-per-GB benchmarking
    large = bytearray()
    for name in ["code.src", "telemetry.json", "docs.md", "arm64.bin", "image.ppm"]:
        large.extend((CORPUS_DIR / name).read_bytes())
    # Repeat 2x to reach ~16MB
    (CORPUS_DIR / "large_mixed.bin").write_bytes(bytes(large) * 2)
    stats["large_mixed.bin"] = len(large) * 2

    # Build a sample nested folder for folder archiving benchmark
    folder = CORPUS_DIR / "sample_folder"
    if folder.exists():
        shutil.rmtree(folder)
    (folder / "src").mkdir(parents=True)
    (folder / "data").mkdir(parents=True)
    (folder / "bin").mkdir(parents=True)
    (folder / "src" / "code.src").write_bytes((CORPUS_DIR / "code.src").read_bytes()[:500_000])
    (folder / "data" / "telemetry.json").write_bytes((CORPUS_DIR / "telemetry.json").read_bytes()[:500_000])
    (folder / "data" / "image.ppm").write_bytes((CORPUS_DIR / "image.ppm").read_bytes())
    (folder / "bin" / "arm64.bin").write_bytes((CORPUS_DIR / "arm64.bin").read_bytes()[:500_000])

    for k, v in stats.items():
        print(f"  {k:20s} {v:>10,d} bytes ({v/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
