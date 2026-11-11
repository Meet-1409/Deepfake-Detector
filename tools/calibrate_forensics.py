"""
calibrate_forensics.py — RealLens
---------------------------------
Measures the forensic checks in model/forensics.py on a folder of original
images and a folder of edited images, so the thresholds can be set from data.

Usage:
    python3 tools/calibrate_forensics.py <originals_dir> <edited_dir> [--n 300]
"""

import argparse
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import forensics

ALLOWED = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def sample(folder, n, seed=0):
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in ALLOWED)
    random.Random(seed).shuffle(files)
    return files[:n]


def run(files):
    rows = []
    for f in files:
        try:
            rows.append(forensics.analyze(f))
        except Exception as ex:
            print(f"  skip {f.name}: {ex}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("originals")
    ap.add_argument("edited")
    ap.add_argument("--n", type=int, default=300)
    args = ap.parse_args()

    groups = {"original": run(sample(args.originals, args.n)),
              "edited": run(sample(args.edited, args.n))}
    checks = [f["check"] for f in groups["original"][0]["findings"]]

    print(f"\n{'check':10s} {'group':9s} {'p10':>7s} {'p50':>7s} {'p90':>7s} {'flagged':>8s}")
    for i, check in enumerate(checks):
        for name, rows in groups.items():
            scores = np.array([r["findings"][i]["score"] for r in rows], dtype=float)
            rate = np.mean([r["findings"][i]["flagged"] for r in rows])
            print(f"{check:10s} {name:9s} {np.percentile(scores,10):7.2f} "
                  f"{np.percentile(scores,50):7.2f} {np.percentile(scores,90):7.2f} {rate:8.1%}")
    print()
    for name, rows in groups.items():
        strong = np.mean([forensics.is_strong_evidence(r) for r in rows])
        print(f"Called edited by the checks alone — {name}: {strong:.1%} of {len(rows)}")


if __name__ == "__main__":
    main()
