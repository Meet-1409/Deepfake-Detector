"""
merge_datasets.py — RealLens
-----------------------------
Links every downloaded dataset in dataset_raw/ into
  dataset/Real/    (label 0: untouched photos)
  dataset/Edited/  (label 1: generated, face-swapped, or edited)

Files are hard-linked, so nothing is copied and no extra disk is used.
Formats the trainer cannot read (TIFF, BMP) are converted to JPEG.
Each file gets a source prefix (ciplab_, manjil_, dfdcfaces_, casia_) that
train_reallens.py uses to report accuracy per dataset. Safe to re-run.

Usage:
    python3 tools/merge_datasets.py
    python3 tools/merge_datasets.py --dry-run
"""

import argparse
import csv
import os
import shutil
from pathlib import Path

import cv2

BASE       = Path(__file__).resolve().parent.parent
RAW        = BASE / "dataset_raw"
REAL_OUT   = BASE / "dataset" / "Real"
EDITED_OUT = BASE / "dataset" / "Edited"
DIRECT     = {".jpg", ".jpeg", ".png"}          # linked as they are
CONVERT    = {".tif", ".tiff", ".bmp"}          # re-saved as JPEG


def place(src, out_dir, name, dry):
    """Link (or convert) src into out_dir as <name>. Returns True if it counts."""
    ext = src.suffix.lower()
    if ext in DIRECT:
        dst = out_dir / f"{name}{ext}"
        if dst.exists() or dry:
            return True
        try:
            os.link(src, dst)
        except OSError:                          # different volume: copy instead
            shutil.copy2(src, dst)
        return True
    if ext in CONVERT:
        dst = out_dir / f"{name}.jpg"
        if dst.exists() or dry:
            return True
        img = cv2.imread(str(src))
        if img is None:
            return False
        cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return True
    return False


def add_folder(folder, out_dir, prefix, dry):
    if not folder.is_dir():
        return 0
    return sum(place(f, out_dir, f"{prefix}_{f.stem}", dry)
               for f in sorted(folder.iterdir()) if f.is_file())


def merge_ciplab(dry):
    """Real faces vs faces retouched in Photoshop by experts."""
    root = RAW / "ciplab" / "real_and_fake_face"
    return (add_folder(root / "training_real", REAL_OUT, "ciplab_r", dry),
            add_folder(root / "training_fake", EDITED_OUT, "ciplab_e", dry))


def merge_manjil(dry):
    """Real faces vs deepfake faces (OpenForensics-based)."""
    r = e = 0
    for split in ("Train", "Validation", "Test"):
        root = RAW / "manjil" / "Dataset" / split
        r += add_folder(root / "Real", REAL_OUT, f"manjil_{split.lower()}_r", dry)
        e += add_folder(root / "Fake", EDITED_OUT, f"manjil_{split.lower()}_e", dry)
    return r, e


def merge_dfdcfaces(dry):
    """Face crops from the Deepfake Detection Challenge; labels in metadata.csv."""
    root = RAW / "dagnelies"
    meta = root / "metadata.csv"
    if not meta.is_file():
        return 0, 0
    r = e = 0
    with open(meta, newline="") as fh:
        for row in csv.DictReader(fh):
            src = root / "faces_224" / (Path(row["videoname"]).stem + ".jpg")
            if not src.is_file():
                continue
            if row["label"] == "REAL":
                r += place(src, REAL_OUT, f"dfdcfaces_r_{src.stem}", dry)
            elif row["label"] == "FAKE":
                e += place(src, EDITED_OUT, f"dfdcfaces_e_{src.stem}", dry)
    return r, e


def merge_casia(dry):
    """CASIA 2.0: untouched photos (Au) vs spliced / copy-moved photos (Tp)."""
    root = RAW / "casia" / "CASIA2"
    return (add_folder(root / "Au", REAL_OUT, "casia_r", dry),
            add_folder(root / "Tp", EDITED_OUT, "casia_e", dry))


def count(folder):
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in DIRECT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Count only, change nothing")
    args = ap.parse_args()

    REAL_OUT.mkdir(parents=True, exist_ok=True)
    EDITED_OUT.mkdir(parents=True, exist_ok=True)

    print("\n=== RealLens — dataset merge ===")
    print(f"  {'source':12s} {'real':>9s} {'edited':>9s}")
    for name, fn in (("ciplab", merge_ciplab), ("manjil", merge_manjil),
                     ("dfdcfaces", merge_dfdcfaces), ("casia", merge_casia)):
        r, e = fn(args.dry_run)
        note = "" if r + e else "   (not downloaded)"
        print(f"  {name:12s} {r:9,d} {e:9,d}{note}")

    if not args.dry_run:
        r, e = count(REAL_OUT), count(EDITED_OUT)
        print(f"\n  dataset/Real   : {r:,} images")
        print(f"  dataset/Edited : {e:,} images")
        print(f"  Total          : {r + e:,} images")
    print("\nNext: python3 tools/train_reallens.py")


if __name__ == "__main__":
    main()
