"""
FreqAttentionNet — Custom Deepfake Detection Architecture
=========================================================
Designed from scratch. No pretrained weights anywhere.

Key ideas:
1. DUAL BRANCH
   - Spatial branch : multi-scale residual CNN reads pixel patterns
   - Frequency branch: 2D FFT magnitude spectrum catches compression
     artifacts and GAN frequency fingerprints that CNNs miss

2. SQUEEZE-EXCITATION ATTENTION
   Each residual block recalibrates channel importance, letting the
   network focus on the most discriminative filters.

3. MULTI-SCALE FEATURE FUSION
   Three different spatial scales are extracted and fused before the
   classifier — the model learns both fine texture and coarse structure.

4. REGULARISATION
   L2 on dense layers; BatchNorm throughout; augmentation and label
   smoothing are applied at training time (in the training script).
"""

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# TensorFlow's graph optimiser (grappler) must stay off. With tensorflow-metal
# on Apple GPUs it rewrites the Dense layers into something that computes wrong
# values in compiled mode, which is the mode model.fit and model.predict use.
# Measured on this model: same weights and image gave 0.97 run correctly and
# 0.43 with the optimiser on; with it off, GPU and CPU agree on every layer.
tf.config.optimizer.set_experimental_options({"disable_meta_optimizer": True})


# ── helpers ───────────────────────────────────────────────────────────────────

def squeeze_excitation(x, ratio=8, name="se"):
    """Channel-wise attention: squeeze → excite → scale."""
    c = x.shape[-1]
    se = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
    se = layers.Dense(max(c // ratio, 1), activation="relu",  name=f"{name}_fc1")(se)
    se = layers.Dense(c,                  activation="sigmoid", name=f"{name}_fc2")(se)
    se = layers.Reshape((1, 1, c), name=f"{name}_reshape")(se)
    return layers.Multiply(name=f"{name}_scale")([x, se])


def residual_block(x, filters, stride=1, name="rb"):
    """
    Pre-activation residual block with SE attention.
    skip connection uses 1×1 conv when shapes differ.
    """
    shortcut = x

    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.ReLU(name=f"{name}_relu1")(x)
    x = layers.Conv2D(filters, 3, strides=stride, padding="same",
                      use_bias=False, name=f"{name}_c1")(x)

    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.ReLU(name=f"{name}_relu2")(x)
    x = layers.Conv2D(filters, 3, padding="same",
                      use_bias=False, name=f"{name}_c2")(x)
    # Normalise the residual before it is added back. Without this the
    # stream's scale grows without bound and training diverges. Starting
    # gamma at zero makes each block begin as an identity mapping.
    x = layers.BatchNormalization(gamma_initializer="zeros", name=f"{name}_bn3")(x)

    x = squeeze_excitation(x, name=f"{name}_se")

    # Match shortcut dimensions
    if stride != 1 or shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, strides=stride,
                                 padding="same", use_bias=False,
                                 name=f"{name}_skip")(shortcut)

    return layers.Add(name=f"{name}_add")([x, shortcut])


def pooled(x, name):
    """BatchNorm + ReLU + global average pooling for one scale."""
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    x = layers.ReLU(name=f"{name}_relu")(x)
    return layers.GlobalAveragePooling2D(name=name)(x)


# ── frequency branch ──────────────────────────────────────────────────────────

def frequency_branch(inp, name="freq"):
    """
    Convert image to 2-D FFT magnitude spectrum (log scale),
    then run a small CNN on it.
    GAN-generated images leave distinct periodic fingerprints in
    the frequency domain that are hard to remove.
    """
    # inp: (B, 256, 256, 3)  → greyscale for FFT
    grey = layers.Lambda(
        lambda t: tf.reduce_mean(t, axis=-1, keepdims=True),
        name=f"{name}_grey"
    )(inp)

    # 2-D FFT magnitude (log-compressed)
    fft = layers.Lambda(
        lambda t: tf.math.log(
            tf.abs(tf.signal.fftshift(
                tf.signal.rfft2d(tf.squeeze(t, axis=-1)),
                axes=1,          # image rows only; never the batch axis
            )) + 1e-8
        )[..., tf.newaxis],
        name=f"{name}_fft"
    )(grey)                      # shape: (B, 256, 129, 1)

    # Resize to match spatial branch scale
    fft = layers.Resizing(64, 64, name=f"{name}_resize")(fft)
    fft = layers.BatchNormalization(name=f"{name}_bn0")(fft)

    x = layers.Conv2D(16, 3, padding="same", activation="relu", name=f"{name}_c1")(fft)
    x = layers.BatchNormalization(name=f"{name}_bn1")(x)
    x = layers.MaxPool2D(2, name=f"{name}_p1")(x)                # 32×32

    x = layers.Conv2D(32, 3, padding="same", activation="relu", name=f"{name}_c2")(x)
    x = layers.BatchNormalization(name=f"{name}_bn2")(x)
    x = layers.MaxPool2D(2, name=f"{name}_p2")(x)                # 16×16

    x = layers.Conv2D(64, 3, padding="same", activation="relu", name=f"{name}_c3")(x)
    x = layers.BatchNormalization(name=f"{name}_bn3")(x)
    x = layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)     # (B, 64)
    return x


# ── spatial branch ────────────────────────────────────────────────────────────

def spatial_branch(inp, name="spat"):
    """
    Multi-scale residual CNN on the raw RGB image.
    Three scales are fused before the classifier.
    """
    # Stem
    x = layers.Conv2D(32, 3, strides=2, padding="same",
                      use_bias=False, name=f"{name}_stem")(inp)   # 128×128
    x = layers.BatchNormalization(name=f"{name}_stem_bn")(x)
    x = layers.ReLU(name=f"{name}_stem_relu")(x)
    x = layers.MaxPool2D(2, name=f"{name}_stem_pool")(x)          # 64×64

    # Scale 1 — 64×64, 64 ch
    x = residual_block(x, 64,  stride=1, name=f"{name}_rb1a")
    x = residual_block(x, 64,  stride=1, name=f"{name}_rb1b")
    scale1 = pooled(x, f"{name}_gap1")  # (B,64)

    # Scale 2 — 32×32, 128 ch
    x = residual_block(x, 128, stride=2, name=f"{name}_rb2a")
    x = residual_block(x, 128, stride=1, name=f"{name}_rb2b")
    scale2 = pooled(x, f"{name}_gap2")  # (B,128)

    # Scale 3 — 16×16, 256 ch
    x = residual_block(x, 256, stride=2, name=f"{name}_rb3a")
    x = residual_block(x, 256, stride=1, name=f"{name}_rb3b")
    scale3 = pooled(x, f"{name}_gap3")  # (B,256)

    # Fuse all scales
    fused = layers.Concatenate(name=f"{name}_fuse")([scale1, scale2, scale3])
    return fused   # (B, 448)


# ── full model ────────────────────────────────────────────────────────────────

def build_freq_attention_net(input_shape=(256, 256, 3), l2=1e-4):
    """
    FreqAttentionNet: fuses spatial residual features with
    frequency-domain fingerprint features for deepfake detection.
    """
    inp = layers.Input(shape=input_shape, name="image_input")

    spatial = spatial_branch(inp)      # (B, 448)
    freq    = frequency_branch(inp)    # (B, 64)

    # Fuse branches
    x = layers.Concatenate(name="branch_fusion")([spatial, freq])  # (B, 512)

    # Classifier head
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="fc1")(x)
    # No Dropout layers: under tensorflow-metal (Apple GPU) Dropout inside
    # model.fit made the loss rise instead of fall (measured: identical
    # data and seed trained correctly on CPU, and on GPU once Dropout was
    # removed). L2, augmentation and label smoothing regularise instead.
    x = layers.Dense(64, activation="relu",
                     kernel_regularizer=regularizers.l2(l2),
                     name="fc2")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    return models.Model(inp, out, name="FreqAttentionNet")


if __name__ == "__main__":
    m = build_freq_attention_net()
    m.summary(line_length=90)
    print(f"\nTotal parameters: {m.count_params():,}")
