#!/usr/bin/env python3
"""Build a diverse ~40MB training dataset strictly disjoint from bench/corpus/."""
import os
import random
import math
import json
from pathlib import Path

TRAIN_DIR = Path("/Users/wsb/lp-gz/train/data")
TRAIN_DIR.mkdir(parents=True, exist_ok=True)

# Files used in bench/corpus/ (we exclude these exact binaries/paths for clean out-of-sample eval)
EXCLUDED_BINS = {"zstd", "git", "tar", "curl", "sqlite3"}


def collect_code_and_text(out_code, out_docs, max_code=12_000_000, max_docs=8_000_000):
    # Use /opt/homebrew/Cellar and /usr/include and /Applications/Hermes Agent.app Python stdlib (disjoint from lp-work & python3.15 used in bench)
    code_roots = [
        "/Applications/Hermes Agent.app/Contents/Resources/agent-payload/tools",
        "/opt/homebrew/include",
        "/opt/homebrew/opt/rustup",
        "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk/usr/include",
    ]
    doc_roots = [
        "/opt/homebrew/share/doc",
        "/usr/share/doc",
        "/Library/Developer/CommandLineTools/usr/share",
    ]
    code_buf = bytearray()
    for root in code_roots:
        if not os.path.exists(root):
            continue
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in (".git", "__pycache__", "node_modules")]
            for fn in fns:
                if fn.endswith((".py", ".h", ".c", ".rs", ".js", ".ts", ".json", ".toml", ".yaml", ".xml", ".html", ".css")):
                    p = os.path.join(dp, fn)
                    try:
                        d = open(p, "rb").read()
                        if 64 <= len(d) <= 200_000:
                            code_buf.extend(d)
                            code_buf.append(10)
                            if len(code_buf) >= max_code:
                                break
                    except OSError:
                        pass
            if len(code_buf) >= max_code:
                break
        if len(code_buf) >= max_code:
            break
    out_code.write_bytes(bytes(code_buf[:max_code]))

    doc_buf = bytearray()
    for root in doc_roots:
        if not os.path.exists(root):
            continue
        for dp, dns, fns in os.walk(root):
            for fn in fns:
                if fn.endswith((".md", ".txt", ".rst", ".1", ".3", ".html", ".man")):
                    p = os.path.join(dp, fn)
                    try:
                        d = open(p, "rb").read()
                        if 64 <= len(d) <= 200_000:
                            doc_buf.extend(d)
                            doc_buf.append(10)
                            if len(doc_buf) >= max_docs:
                                break
                    except OSError:
                        pass
            if len(doc_buf) >= max_docs:
                break
        if len(doc_buf) >= max_docs:
            break
    out_docs.write_bytes(bytes(doc_buf[:max_docs]))
    return len(code_buf[:max_code]), len(doc_buf[:max_docs])


def collect_binaries(out_bin, max_bytes=10_000_000):
    buf = bytearray()
    for bindir in ["/usr/bin", "/bin", "/opt/homebrew/bin"]:
        if not os.path.exists(bindir):
            continue
        for fn in sorted(os.listdir(bindir)):
            if fn in EXCLUDED_BINS:
                continue
            p = os.path.join(bindir, fn)
            if os.path.isfile(p) and not os.path.islink(p):
                try:
                    d = open(p, "rb").read()
                    if len(d) >= 4096:
                        buf.extend(d[:500_000])
                        if len(buf) >= max_bytes:
                            break
                except OSError:
                    pass
        if len(buf) >= max_bytes:
            break
    out_bin.write_bytes(bytes(buf[:max_bytes]))
    return len(buf[:max_bytes])


def build_synthetic_structured(out_struct, target_bytes=6_000_000):
    """Diverse structured formats: JSON, CSV, TSV, INI, HTTP logs (different schema from bench)."""
    rng = random.Random(777)
    buf = bytearray()
    words = ["alpha", "beta", "gamma", "delta", "omega", "node", "cache", "worker", "queue", "shard", "metric", "event", "trace", "span"]
    # JSON objects with varying keys
    for i in range(18_000):
        obj = {
            "seq": i,
            "timestamp": 1700000000 + i * rng.randint(1, 5),
            "host": f"{rng.choice(words)}-{rng.randint(1, 32):02d}.internal",
            "ok": rng.random() > 0.08,
            "cpu": round(rng.uniform(0.5, 99.5), 2),
            "mem_mb": rng.randint(256, 32768),
            "tags": [rng.choice(words), rng.choice(words)],
        }
        buf.extend((json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8"))
    # CSV records
    buf.extend(b"id,date,category,amount,balance,status\n")
    bal = 10000.0
    for i in range(40_000):
        amt = round(rng.uniform(-500.0, 500.0), 2)
        bal = round(bal + amt, 2)
        line = f"{i},2026-{(i%12)+1:02d}-{(i%28)+1:02d},{rng.choice(words)},{amt:.2f},{bal:.2f},{rng.choice(['OK','PENDING','RETRY'])}\n"
        buf.extend(line.encode("utf-8"))
    out_struct.write_bytes(bytes(buf[:target_bytes]))
    return len(buf[:target_bytes])


def build_synthetic_media_and_random(out_media, target_bytes=4_000_000):
    """Smooth 2D RGB images, 16-bit audio waveforms, and a slice of random bytes so model handles high-entropy cleanly."""
    rng = random.Random(314)
    buf = bytearray()
    # Smooth RGB patches (various frequencies + noise)
    for img_idx in range(4):
        w, h = 256, 256
        buf.extend(f"P6\n{w} {h}\n255\n".encode("ascii"))
        fx = 0.01 + 0.01 * img_idx
        fy = 0.015 + 0.008 * img_idx
        for y in range(h):
            for x in range(w):
                r = int(128 + 90 * math.sin(x * fx + y * 0.005) + rng.randint(-4, 4))
                g = int(128 + 80 * math.cos(y * fy - x * 0.007) + rng.randint(-4, 4))
                b = int(128 + 70 * math.sin((x - y) * 0.01) + rng.randint(-4, 4))
                buf.append(max(0, min(255, r)))
                buf.append(max(0, min(255, g)))
                buf.append(max(0, min(255, b)))
    # Smooth 16-bit PCM-like audio
    for i in range(500_000):
        v = int(20000 * math.sin(i * 0.05) + 5000 * math.sin(i * 0.13) + rng.randint(-50, 50))
        v = max(-32768, min(32767, v))
        buf.extend(v.to_bytes(2, "little", signed=True))
    # 500KB uniform random so model learns high-entropy regime
    buf.extend(rng.randbytes(500_000))
    out_media.write_bytes(bytes(buf[:target_bytes]))
    return len(buf[:target_bytes])


def main():
    c, d = collect_code_and_text(TRAIN_DIR / "train_code.bin", TRAIN_DIR / "train_docs.bin")
    b = collect_binaries(TRAIN_DIR / "train_macho.bin")
    s = build_synthetic_structured(TRAIN_DIR / "train_struct.bin")
    m = build_synthetic_media_and_random(TRAIN_DIR / "train_media.bin")
    total = c + d + b + s + m
    print(f"Training corpus built ({total/1e6:.2f} MB total):")
    print(f"  code:   {c/1e6:5.2f} MB")
    print(f"  docs:   {d/1e6:5.2f} MB")
    print(f"  macho:  {b/1e6:5.2f} MB")
    print(f"  struct: {s/1e6:5.2f} MB")
    print(f"  media:  {m/1e6:5.2f} MB")


if __name__ == "__main__":
    main()
