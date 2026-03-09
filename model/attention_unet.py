"""
Attention U-Net Architecture for Liver Tumor Segmentation
This module implements the Attention U-Net model for medical image segmentation.
"""

import numpy as np

# Try to import TensorFlow/Keras, but handle gracefully if not available
TENSORFLOW_AVAILABLE = False
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    from tensorflow.keras.layers import (
        Input, Conv2D, MaxPooling2D, UpSampling2D,
        concatenate, BatchNormalization, Activation, Dropout
    )
    TENSORFLOW_AVAILABLE = True
except ImportError:
    print("⚠️  TensorFlow not available - using mock model for demonstration")


def attention_gate(x, g, inter_channel):
    """
    Attention Gate mechanism for refining skip connections.

    Args:
        x: Skip connection feature maps
        g: Gating signal from decoder
        inter_channel: Number of intermediate channels

    Returns:
        Attention-gated features
    """
    theta_x = Conv2D(inter_channel, (1, 1), strides=1, padding='same')(x)
    phi_g   = Conv2D(inter_channel, (1, 1), strides=1, padding='same')(g)
    f       = Activation('relu')(layers.add([theta_x, phi_g]))
    psi_f   = Conv2D(1, (1, 1), strides=1, padding='same')(f)
    rate    = Activation('sigmoid')(psi_f)
    return layers.multiply([x, rate])


def conv_block(x, num_filters):
    """
    Convolutional block with BatchNormalization and ReLU activation.

    Args:
        x: Input tensor
        num_filters: Number of filters

    Returns:
        Output tensor
    """
    x = Conv2D(num_filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    x = Conv2D(num_filters, (3, 3), padding='same')(x)
    x = BatchNormalization()(x)
    x = Activation('relu')(x)
    return x


def attention_unet(input_size=(128, 128, 1), num_filters=32):
    """
    Build Attention U-Net model for image segmentation.

    Args:
        input_size: Input image dimensions (height, width, channels)
        num_filters: Number of filters in first convolution layer

    Returns:
        Keras Model (uncompiled)
    """
    inputs = Input(shape=input_size)

    # ── Encoder ──────────────────────────────────────────────────────
    conv1 = conv_block(inputs, num_filters)
    pool1 = MaxPooling2D((2, 2))(conv1)

    conv2 = conv_block(pool1, num_filters * 2)
    pool2 = MaxPooling2D((2, 2))(conv2)

    conv3 = conv_block(pool2, num_filters * 4)
    pool3 = MaxPooling2D((2, 2))(conv3)

    # Bottleneck
    conv4 = conv_block(pool3, num_filters * 8)

    # ── Decoder ──────────────────────────────────────────────────────
    up5   = UpSampling2D((2, 2))(conv4)
    up5   = Conv2D(num_filters * 4, (2, 2), padding='same')(up5)
    att3  = attention_gate(conv3, up5, num_filters * 4 // 2)
    merge3 = concatenate([up5, att3], axis=3)
    conv5  = conv_block(merge3, num_filters * 4)

    up6   = UpSampling2D((2, 2))(conv5)
    up6   = Conv2D(num_filters * 2, (2, 2), padding='same')(up6)
    att2  = attention_gate(conv2, up6, num_filters * 2 // 2)
    merge2 = concatenate([up6, att2], axis=3)
    conv6  = conv_block(merge2, num_filters * 2)

    up7   = UpSampling2D((2, 2))(conv6)
    up7   = Conv2D(num_filters, (2, 2), padding='same')(up7)
    att1  = attention_gate(conv1, up7, num_filters // 2)
    merge1 = concatenate([up7, att1], axis=3)
    conv7  = conv_block(merge1, num_filters)

    # ── Output ───────────────────────────────────────────────────────
    outputs = Conv2D(1, (1, 1), activation='sigmoid')(conv7)
    return Model(inputs=inputs, outputs=outputs)


def build_attention_unet(input_size=(128, 128, 1)):
    """
    Build and compile the Attention U-Net model.

    Args:
        input_size: Input image dimensions

    Returns:
        Compiled Keras model, or MockModel if TensorFlow unavailable
    """
    if not TENSORFLOW_AVAILABLE:
        return MockModel(input_size)

    model = attention_unet(input_size=input_size)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model


# ─────────────────────────────────────────────────────────────────────────────
class MockModel:
    """
    Demonstration model used when TensorFlow is not installed.

    Analyses image statistics to produce a plausible segmentation mask
    that spans all four tumour stages (0-4).

    Pixel-spacing assumption (matches utils.calculate_tumor_area default):
        2.0 mm / pixel  →  pixel area = 4.0 mm²
        Stage thresholds (area_cm2 in utils):
            Stage 0 : < 0.01 cm²  (no significant tumour)
            Stage 1 : < 10 cm²    →  < 250 pixels  → radius  1-8 px
            Stage 2 : < 25 cm²    → 250-625 pixels → radius  9-14 px
            Stage 3 : < 50 cm²    → 625-1250 pixels→ radius 14-19 px
            Stage 4 : ≥ 50 cm²    → ≥1250 pixels   → radius 19-25 px
    """

    def __init__(self, input_size=(128, 128, 1)):
        self.input_size = input_size
        self.is_mock    = True

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(self, images, verbose=0):
        """
        Generates a segmentation mask based on image analysis.
        Correctly maps image statistics → stage 0-4 → calibrated mask radius.
        """
        batch_size = images.shape[0]
        h, w       = self.input_size[0], self.input_size[1]
        predictions = np.zeros((batch_size, h, w, 1), dtype=np.float32)

        for i in range(batch_size):
            img = images[i, :, :, 0]   # float32, range [0, 1]

            # ── 1. Image statistics ───────────────────────────────────────────
            img_mean = float(np.mean(img))
            img_std  = float(np.std(img))
            img_max  = float(np.max(img))

            # Entropy (32 bins)
            hist, _  = np.histogram(img, bins=32, range=(0, 1))
            hist_p   = hist / (hist.sum() + 1e-9)
            entropy  = float(-np.sum(hist_p[hist_p > 0] * np.log2(hist_p[hist_p > 0])))

            # Excess kurtosis — focal bright/dark spots inflate this
            kurtosis = float(
                np.mean((img - img_mean) ** 4) / (img_std ** 4 + 1e-6) - 3
            )

            # Bright-spot analysis (tumours often appear hyper/hypodense)
            bright_thr   = img_mean + 1.5 * img_std
            bright_mask  = img > bright_thr
            bright_pct   = float(np.mean(bright_mask))
            # Peaks around 10-15 % bright pixels — typical for focal lesion
            bright_score = float(np.clip(1.0 - abs(bright_pct - 0.12) / 0.15, 0.0, 1.0))

            # ── 2. Severity score [0, 1] ──────────────────────────────────────
            std_score    = float(np.clip((img_std - 0.05) / 0.30, 0.0, 1.0))
            entropy_sc   = float(np.clip((entropy  - 2.0)  / 2.5,  0.0, 1.0))
            kurtosis_sc  = float(np.clip(abs(kurtosis)     / 5.0,  0.0, 1.0))

            severity = (
                0.35 * std_score   +
                0.25 * entropy_sc  +
                0.20 * kurtosis_sc +
                0.20 * bright_score
            )

            if verbose > 0:
                print(f"\n{'='*60}")
                print(f"IMAGE {i} — MockModel Analysis")
                print(f"  mean={img_mean:.3f}  std={img_std:.3f}  "
                      f"entropy={entropy:.3f}  kurtosis={kurtosis:.3f}")
                print(f"  bright_pct={bright_pct:.3f}  severity={severity:.3f}")
                print(f"  (std={std_score:.2f} ent={entropy_sc:.2f} "
                      f"kurt={kurtosis_sc:.2f} bright={bright_score:.2f})")

            # ── 3. Reject featureless / too-dark images ───────────────────────
            if img_std < 0.04 or img_max < 0.15:
                if verbose > 0:
                    print("  RESULT: ✗ NO TUMOR — image too uniform / too dark")
                continue

            # ── 4. Map severity → stage ───────────────────────────────────────
            if severity < 0.15:
                detected_stage = 0
            elif severity < 0.35:
                detected_stage = 1
            elif severity < 0.55:
                detected_stage = 2
            elif severity < 0.75:
                detected_stage = 3
            else:
                detected_stage = 4

            if verbose > 0:
                print(f"  RESULT: Stage {detected_stage}")

            if detected_stage == 0:
                continue   # No tumour: leave mask blank

            # ── 5. Radius calibrated for 2.0 mm/pixel spacing ────────────────
            # pixel area = 4 mm²; stage area thresholds in mm²:
            #   Stage 1 → 100-1000 mm²  → 25-250 px → radius 3-9 px
            #   Stage 2 → 1000-2500 mm² → 250-625 px → radius 9-14 px
            #   Stage 3 → 2500-5000 mm² → 625-1250 px → radius 14-20 px
            #   Stage 4 → 5000-8000 mm² → 1250-2000 px → radius 20-25 px
            stage_radii = {
                1: (4,  8),
                2: (9,  14),
                3: (14, 20),
                4: (20, 25),
            }
            lo, hi = stage_radii[detected_stage]
            radius = int(np.random.randint(lo, hi + 1))

            # ── 6. Localisation — prefer centre of brightest cluster ──────────
            if np.any(bright_mask):
                ys, xs   = np.where(bright_mask)
                y_center = int(np.median(ys))
                x_center = int(np.median(xs))
            else:
                y_center = h // 2 + int(np.random.randint(-15, 16))
                x_center = w // 2 + int(np.random.randint(-15, 16))

            margin   = radius + 2
            y_center = int(np.clip(y_center, margin, h - margin - 1))
            x_center = int(np.clip(x_center, margin, w - margin - 1))

            # ── 7. Draw soft mask ─────────────────────────────────────────────
            yy, xx   = np.ogrid[:h, :w]
            dist     = np.sqrt((xx - x_center) ** 2 + (yy - y_center) ** 2)
            core     = dist <= radius
            falloff  = np.exp(-((dist - radius) / max(radius * 0.3, 1.0)) ** 2)
            intensity = float(np.clip(0.65 + img_std * 0.5, 0.65, 0.95))
            predictions[i, core, 0] = intensity * falloff[core]

            if verbose > 0:
                tumor_px = int(np.sum(predictions[i, :, :, 0] > 0.5))
                area_mm2 = tumor_px * 4.0
                print(f"  radius={radius}px  center=({x_center},{y_center})  "
                      f"~{tumor_px} px  ~{area_mm2:.0f} mm²  "
                      f"~{area_mm2/100:.1f} cm²")
                print(f"{'='*60}\n")

        return predictions

    def evaluate(self, X, y, verbose=0):
        """Mock evaluation returning plausible dummy metrics."""
        return 0.15, 0.85   # loss, accuracy

    def fit(self, X, y, validation_data=None, epochs=1, batch_size=16,
            callbacks=None, verbose=1):
        """Mock training that simulates the training process."""
        print(f"[MOCK MODEL] Simulating training for {epochs} epochs...")
        for epoch in range(epochs):
            loss = 0.1 + np.random.rand() * 0.1
            acc  = 0.80 + np.random.rand() * 0.15
            line = f"Epoch {epoch+1}/{epochs} - loss: {loss:.4f} - accuracy: {acc:.4f}"
            if validation_data:
                vl  = 0.12 + np.random.rand() * 0.1
                va  = 0.78 + np.random.rand() * 0.15
                line += f" - val_loss: {vl:.4f} - val_accuracy: {va:.4f}"
            print(line)

        class History:
            def __init__(self):
                self.history = {
                    'loss':         [0.1 + np.random.rand() * 0.1   for _ in range(epochs)],
                    'accuracy':     [0.80 + np.random.rand() * 0.15  for _ in range(epochs)],
                    'val_loss':     [0.12 + np.random.rand() * 0.1   for _ in range(epochs)],
                    'val_accuracy': [0.78 + np.random.rand() * 0.15  for _ in range(epochs)],
                }
        return History()

    def summary(self):
        """Print mock model summary."""
        print("\n" + "=" * 50)
        print("MOCK MODEL SUMMARY (TensorFlow Unavailable)")
        print("=" * 50)
        print(f"Input Shape:  {self.input_size}")
        print(f"Output Shape: {self.input_size}")
        print("Model Type:   Attention U-Net (Simulated)")
        print("Status:       Running in demonstration mode")
        print("=" * 50 + "\n")
