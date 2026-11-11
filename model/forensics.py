"""
forensics.py — RealLens
-----------------------
Classic image-forensic checks that look for signs an original photo was
edited (retouched, spliced, cloned, re-saved by an editor). They complement
the neural network, which is trained mostly on generated and swapped faces.

Each check returns a score and a flag. A flag is a hint, never proof: light
edits such as a small crop or brightness change usually leave no trace, and
heavy compression or busy textures can trigger a false flag.

Checks:
  metadata    editing-software tag left in EXIF / XMP
  ela         Error Level Analysis: regions that recompress differently
  noise       sensor-noise level that differs between regions
  copy_move   a region duplicated elsewhere in the same image
"""

import io
from collections import Counter

import cv2
import numpy as np
from PIL import Image

# Thresholds were set on a sample of the CASIA 2.0 dataset; see
# tools/calibrate_forensics.py to re-measure them.
ELA_THRESHOLD = 6.0
NOISE_THRESHOLD = 1.1
COPY_MOVE_MIN_MATCHES = 12

EDITING_SOFTWARE = (
    "photoshop", "lightroom", "gimp", "snapseed", "picsart", "facetune",
    "affinity", "pixelmator", "paint.net", "canva", "luminar", "capture one",
    "photoscape", "faceapp", "meitu", "vsco", "polarr", "pixlr", "fotor",
    "stable diffusion", "midjourney", "dall", "firefly",
)


def check_metadata(path):
    """Look for an editing program named in the file's metadata."""
    software = ""
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            software = str(exif.get(0x0131, "") or "")          # Software tag
            xmp = img.info.get("xmp") or img.info.get("XML:com.adobe.xmp") or b""
            if isinstance(xmp, bytes):
                xmp = xmp.decode("utf-8", "ignore")
            haystack = f"{software} {xmp}".lower()
    except Exception:
        return {"check": "metadata", "flagged": False, "score": 0.0,
                "detail": "Metadata could not be read"}

    hit = next((name for name in EDITING_SOFTWARE if name in haystack), None)
    if hit:
        label = software.strip() or hit.title()
        return {"check": "metadata", "flagged": True, "score": 1.0,
                "detail": f"File was saved by editing software ({label})"}
    return {"check": "metadata", "flagged": False, "score": 0.0,
            "detail": "No editing software named in the metadata"}


def _ela_map(rgb, quality=90):
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    resaved = np.array(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))
    return np.abs(rgb.astype(np.int16) - resaved.astype(np.int16)).max(axis=2)


def _block_means(arr, block):
    h, w = arr.shape[0] // block * block, arr.shape[1] // block * block
    if h == 0 or w == 0:
        return np.zeros((1, 1), dtype=np.float32)
    a = arr[:h, :w].astype(np.float32)
    return a.reshape(h // block, block, w // block, block).mean(axis=(1, 3))


def check_ela(rgb):
    """
    Error Level Analysis. Re-save as JPEG and measure how much each block
    changes. A pasted or repainted region often stands out from the rest.
    Score: how far the most-changed blocks sit above the typical block.
    """
    blocks = _block_means(_ela_map(rgb), 16).flatten()
    typical = float(np.median(blocks)) + 0.5
    score = float(np.percentile(blocks, 99)) / typical
    flagged = score > ELA_THRESHOLD
    detail = ("Some regions recompress very differently from the rest (possible pasted or retouched area)"
              if flagged else "Compression error is even across the image")
    return {"check": "ela", "flagged": flagged, "score": round(score, 2), "detail": detail}


def check_noise(gray):
    """
    Sensor noise should be similar across one photo. Measure the noise level
    per block (ignoring flat and clipped areas) and report how uneven it is.
    """
    g = gray.astype(np.float32)
    residual = g - cv2.medianBlur(gray, 3).astype(np.float32)
    block = 32
    h, w = g.shape[0] // block * block, g.shape[1] // block * block
    if h < block * 4 or w < block * 4:
        return {"check": "noise", "flagged": False, "score": 0.0,
                "detail": "Image too small for a noise check"}
    r = residual[:h, :w].reshape(h // block, block, w // block, block)
    stds = r.std(axis=(1, 3)).flatten()
    means = _block_means(g, block).flatten()
    usable = stds[(means > 20) & (means < 235) & (stds > 0.05)]
    if usable.size < 16:
        return {"check": "noise", "flagged": False, "score": 0.0,
                "detail": "Not enough textured area for a noise check"}
    med = float(np.median(usable))
    mad = float(np.median(np.abs(usable - med)))
    score = mad / (med + 1e-6)
    flagged = score > NOISE_THRESHOLD
    detail = ("Noise level differs strongly between regions (possible composite)"
              if flagged else "Noise level is consistent across the image")
    return {"check": "noise", "flagged": flagged, "score": round(score, 2), "detail": detail}


def check_copy_move(gray):
    """
    Find keypoints whose surroundings appear twice in the image, shifted by
    the same offset. Many matches sharing one offset suggest a cloned region.
    """
    scale = 900.0 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=2000)
    kps, desc = orb.detectAndCompute(gray, None)
    if desc is None or len(kps) < 20:
        return {"check": "copy_move", "flagged": False, "score": 0,
                "detail": "Not enough detail for a clone check"}
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(desc, desc, k=3)
    shifts = Counter()
    for group in matches:
        for m in group[1:]:                      # group[0] is the point itself
            if m.distance > 20:
                continue
            (x1, y1), (x2, y2) = kps[m.queryIdx].pt, kps[m.trainIdx].pt
            dx, dy = x2 - x1, y2 - y1
            if dx * dx + dy * dy < 40 * 40:      # too close: same texture
                continue
            if dx < 0 or (dx == 0 and dy < 0):   # count each pair once
                dx, dy = -dx, -dy
            shifts[(round(dx / 6), round(dy / 6))] += 1
    best = max(shifts.values()) if shifts else 0
    flagged = best >= COPY_MOVE_MIN_MATCHES
    detail = (f"A region appears twice in the image ({best} matching points share one offset)"
              if flagged else "No duplicated region found")
    return {"check": "copy_move", "flagged": flagged, "score": int(best), "detail": detail}


def analyze(path):
    """Run every check. Returns {'findings': [...], 'flags': int}."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Could not load image from {path}")
    # Work at a bounded size so results do not depend on resolution.
    scale = 1600.0 / max(bgr.shape[:2])
    if scale < 1:
        bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    findings = [
        check_metadata(path),
        check_ela(rgb),
        check_noise(gray),
        check_copy_move(gray),
    ]
    return {"findings": findings, "flags": sum(f["flagged"] for f in findings)}


def is_strong_evidence(report):
    """
    True when the checks alone justify calling the image edited: an editor
    named in the metadata, a cloned region, or two independent flags.
    """
    flagged = {f["check"] for f in report["findings"] if f["flagged"]}
    return "metadata" in flagged or "copy_move" in flagged or len(flagged) >= 2
