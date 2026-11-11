"""
train_reallens.py — RealLens
-----------------------------
Trains FreqAttentionNet (model/architecture.py) from random weights on
dataset/Real and dataset/Edited. No pretrained weights are used.

  - Seeded shuffle, then train / validation / test split per class
  - tf.data input pipeline (parallel decoding, low RAM, skips unreadable files)
  - Augmentation: flip, crop-zoom, brightness, contrast, saturation, JPEG re-save
  - Class weights, label smoothing, cosine learning-rate decay
  - Best checkpoint by validation AUC; Ctrl-C stops early and still evaluates
  - Threshold tuned on validation; final numbers on the held-out test set,
    overall and per source dataset

Usage:
    python3 tools/train_reallens.py
    python3 tools/train_reallens.py --epochs 30 --steps-per-epoch 3000
    python3 tools/train_reallens.py --epochs 2 --steps-per-epoch 50 --limit 4000   # smoke test
"""

import argparse
import json
import math
import random
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             f1_score, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model.architecture import build_freq_attention_net

BASE        = Path(__file__).resolve().parent.parent
REAL_DIR    = BASE / "dataset" / "Real"
EDITED_DIR  = BASE / "dataset" / "Edited"
OUT_DIR     = BASE / "pretrained"
WEIGHTS     = OUT_DIR / "reallens.h5"
BEST_CKPT   = OUT_DIR / "reallens_best.h5"
THRESHOLD_F = OUT_DIR / "threshold.txt"
HISTORY_F   = OUT_DIR / "training_history.json"
ALLOWED     = {".jpg", ".jpeg", ".png"}
IMG_SIZE    = 256

# Filename prefixes written by tools/merge_datasets.py
SOURCES = ("ciplab", "manjil", "dfdcfaces", "casia")


def source_of(path):
    prefix = Path(path).name.split("_", 1)[0]
    return prefix if prefix in SOURCES else "stylegan140k"


# ── split ─────────────────────────────────────────────────────────────────────
def split_files(val_split, test_split, limit=None, seed=42):
    """Returns {'train'|'val'|'test': (paths, labels)}, shuffled with a fixed seed."""
    parts = {name: ([], []) for name in ("train", "val", "test")}
    for folder, label in ((REAL_DIR, 0), (EDITED_DIR, 1)):
        files = sorted(str(p) for p in folder.iterdir()
                       if p.suffix.lower() in ALLOWED and p.is_file())
        random.Random(seed).shuffle(files)
        if limit:
            files = files[:limit // 2]
        n_test = int(len(files) * test_split)
        n_val = int(len(files) * val_split)
        chunks = {"test": files[:n_test],
                  "val": files[n_test:n_test + n_val],
                  "train": files[n_test + n_val:]}
        for name, chunk in chunks.items():
            parts[name][0].extend(chunk)
            parts[name][1].extend([label] * len(chunk))
        print(f"  {'Real' if label == 0 else 'Edited':6s} — train: {len(chunks['train']):,}  "
              f"val: {len(chunks['val']):,}  test: {len(chunks['test']):,}")
    return parts


# ── input pipeline ────────────────────────────────────────────────────────────
def load_image(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return tf.cast(img, tf.float32) / 255.0, tf.cast(label, tf.float32)


def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    # Random crop-zoom (keeps 85-100% of the frame)
    frac = tf.random.uniform([], 0.85, 1.0)
    size = tf.cast(frac * IMG_SIZE, tf.int32)
    img = tf.image.random_crop(img, tf.stack([size, size, 3]))
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    img = tf.image.random_brightness(img, 0.15)
    img = tf.image.random_contrast(img, 0.8, 1.25)
    img = tf.image.random_saturation(img, 0.8, 1.25)
    img = tf.clip_by_value(img, 0.0, 1.0)
    # Re-save as JPEG half of the time, so the file format and compression
    # level cannot be used as a shortcut for the label.
    if tf.random.uniform([]) < 0.5:
        u8 = tf.image.convert_image_dtype(img, tf.uint8, saturate=True)
        u8 = tf.image.random_jpeg_quality(u8, 55, 95)
        img = tf.image.convert_image_dtype(u8, tf.float32)
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img, label


def make_dataset(paths, labels, batch_size, training):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=42, reshuffle_each_iteration=True).repeat()
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.apply(tf.data.experimental.ignore_errors())      # unreadable files
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def make_eval_dataset(paths, labels, batch_size):
    """Like make_dataset, but also yields the path so results can be grouped."""
    def load(path, label):
        img, lab = load_image(path, label)
        return img, lab, path
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.apply(tf.data.experimental.ignore_errors())
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def predict_all(model, paths, labels, batch_size):
    y_true, y_prob, used = [], [], []
    for X, y, p in make_eval_dataset(paths, labels, batch_size):
        y_prob.extend(model.predict_on_batch(X).flatten())
        y_true.extend(y.numpy())
        used.extend(s.decode() for s in p.numpy())
    return np.array(y_true).astype(int), np.array(y_prob), used


# ── evaluation ────────────────────────────────────────────────────────────────
def tune_threshold(y_true, y_prob):
    best_t, best_f1 = 0.5, 0.0
    for t in np.arange(0.20, 0.80, 0.005):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def per_source_report(y_true, y_prob, paths, threshold):
    groups = defaultdict(list)
    for yt, yp, p in zip(y_true, y_prob, paths):
        groups[source_of(p)].append((yt, yp >= threshold))
    rows = {}
    print(f"\n  {'source':14s} {'images':>8s} {'accuracy':>9s}")
    for name, items in sorted(groups.items()):
        acc = float(np.mean([yt == pred for yt, pred in items]))
        rows[name] = {"images": len(items), "accuracy": acc}
        print(f"  {name:14s} {len(items):8,d} {acc:9.1%}")
    return rows


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Train RealLens FreqAttentionNet from scratch")
    ap.add_argument("--epochs",          type=int,   default=30)
    ap.add_argument("--steps-per-epoch", type=int,   default=3000,
                    help="Batches per epoch (an epoch need not be the whole dataset)")
    ap.add_argument("--batch-size",      type=int,   default=32)
    ap.add_argument("--lr-max",          type=float, default=3e-4)
    ap.add_argument("--lr-min",          type=float, default=1e-6)
    ap.add_argument("--val-split",       type=float, default=0.05)
    ap.add_argument("--test-split",      type=float, default=0.05)
    ap.add_argument("--limit",           type=int,   default=None,
                    help="Use only this many images in total (for a quick smoke test)")
    ap.add_argument("--l2",              type=float, default=1e-4)
    ap.add_argument("--resume",          type=str,   default=None,
                    help="Weights file to continue from (e.g. pretrained/reallens_best.h5)")
    ap.add_argument("--initial-epoch",   type=int,   default=0,
                    help="With --resume: number of epochs already completed by those weights")
    args = ap.parse_args()

    print("\n" + "=" * 55)
    print("   RealLens — FreqAttentionNet, trained from scratch")
    print("=" * 55)
    print(f"  GPU        : {bool(tf.config.list_physical_devices('GPU'))}")
    print(f"  epochs     : {args.epochs} x {args.steps_per_epoch} steps x batch {args.batch_size}")
    print(f"  lr         : {args.lr_max:.0e} → {args.lr_min:.0e} (cosine)\n")

    print("Splitting dataset …")
    parts = split_files(args.val_split, args.test_split, args.limit)
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = parts["train"], parts["val"], parts["test"]
    steps = min(args.steps_per_epoch, math.ceil(len(tr_p) / args.batch_size))
    passes = args.epochs * steps * args.batch_size / len(tr_p)
    print(f"  This run sees each training image about {passes:.1f} times.\n")

    n_real, n_edit = tr_y.count(0), tr_y.count(1)
    class_weight = {0: len(tr_y) / (2 * n_real), 1: len(tr_y) / (2 * n_edit)}

    train_ds = make_dataset(tr_p, tr_y, args.batch_size, training=True)
    val_ds = make_dataset(va_p, va_y, args.batch_size, training=False)

    model = build_freq_attention_net(input_shape=(IMG_SIZE, IMG_SIZE, 3), l2=args.l2)
    total_params = model.count_params()
    print(f"FreqAttentionNet: {total_params:,} parameters")
    model.compile(
        optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=args.lr_max, clipnorm=1.0),
        loss=tf.keras.losses.BinaryCrossentropy(label_smoothing=0.05),
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )

    def cosine(epoch, _lr):
        return args.lr_min + 0.5 * (args.lr_max - args.lr_min) * \
            (1 + math.cos(math.pi * epoch / max(args.epochs, 1)))

    OUT_DIR.mkdir(exist_ok=True)
    best_so_far = None
    if args.resume:
        model.load_weights(args.resume)
        print(f"Resuming from {args.resume} after epoch {args.initial_epoch}; "
              "scoring it on the validation set …")
        best_so_far = float(model.evaluate(val_ds, verbose=0, return_dict=True)["auc"])
        print(f"  val_auc to beat: {best_so_far:.5f}")
        if Path(args.resume).resolve() != BEST_CKPT.resolve():
            model.save_weights(str(BEST_CKPT))   # so a worse continuation still ends on these weights
    else:
        BEST_CKPT.unlink(missing_ok=True)    # never evaluate a checkpoint from an older run
    callbacks = [
        tf.keras.callbacks.LearningRateScheduler(cosine),
        tf.keras.callbacks.ModelCheckpoint(
            str(BEST_CKPT), monitor="val_auc", mode="max",
            save_best_only=True, save_weights_only=True, verbose=1,
            initial_value_threshold=best_so_far),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=6, verbose=1),
    ]

    print("\nTraining … (Ctrl-C stops early and keeps the best checkpoint)\n")
    history = {}
    try:
        history = model.fit(
            train_ds, steps_per_epoch=steps, epochs=args.epochs,
            initial_epoch=args.initial_epoch,
            validation_data=val_ds, class_weight=class_weight,
            callbacks=callbacks, verbose=1,
        ).history
    except KeyboardInterrupt:
        print("\nStopped by user.")

    if not BEST_CKPT.exists():
        sys.exit("No checkpoint was saved (training stopped before the first epoch finished).")
    model.load_weights(str(BEST_CKPT))

    print("\nTuning the threshold on the validation set …")
    y_true, y_prob, _ = predict_all(model, va_p, va_y, args.batch_size)
    threshold = tune_threshold(y_true, y_prob)
    print(f"  Threshold: {threshold:.3f}")

    print("\nEvaluating on the held-out test set …")
    y_true, y_prob, used = predict_all(model, te_p, te_y, args.batch_size)
    preds = (y_prob >= threshold).astype(int)
    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, zero_division=0)
    auc = roc_auc_score(y_true, y_prob)
    print(classification_report(y_true, preds, target_names=["Real", "Edited"]))
    by_source = per_source_report(y_true, y_prob, used, threshold)

    if WEIGHTS.exists():
        backup = OUT_DIR / f"reallens_backup_{datetime.now():%Y%m%d_%H%M%S}.h5"
        shutil.copy(WEIGHTS, backup)
        print(f"\nBacked up old weights → {backup.name}")
    model.save_weights(str(WEIGHTS))
    THRESHOLD_F.write_text(str(round(threshold, 4)))
    HISTORY_F.write_text(json.dumps({
        "history": {k: [float(v) for v in vals] for k, vals in history.items()},
        "threshold": threshold,
        "test_accuracy": acc, "test_f1": f1, "test_roc_auc": auc,
        "test_by_source": by_source,
        "split_counts": {k: len(v[0]) for k, v in parts.items()},
        "total_params": total_params,
    }, indent=2))

    print(f"\n{'=' * 55}")
    print("  RESULTS on the held-out test set")
    print(f"  Accuracy  : {acc * 100:.2f}%")
    print(f"  F1 score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  Threshold : {threshold:.3f}")
    print(f"{'=' * 55}")
    print(f"\nSaved {WEIGHTS.name}, {THRESHOLD_F.name}, {HISTORY_F.name} in pretrained/.")
    print("Restart app.py to use RealLens.")


if __name__ == "__main__":
    main()
