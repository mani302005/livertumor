"""
Training pipeline for Attention U-Net model.
Loads data, trains the model, and saves the trained model.
"""

import os
import logging
import numpy as np
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---- TensorFlow ----
TENSORFLOW_AVAILABLE = False
try:
    from tensorflow import keras
    from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
    TENSORFLOW_AVAILABLE = True
    logger.info("TensorFlow loaded for training.")
except ImportError:
    logger.warning("TensorFlow not available — training functions will use MockModel.")
    keras = None
    ModelCheckpoint = EarlyStopping = ReduceLROnPlateau = None

# ---- Local imports ----
try:
    from .attention_unet import build_attention_unet
    from .utils import load_data, split_data, dice_coefficient, iou_score
    from .losses import combined_loss, dice_loss, dice_metric
except ImportError:
    # Fallback for direct execution: python model/train.py
    from attention_unet import build_attention_unet          # pragma: no cover
    from utils import load_data, split_data, dice_coefficient, iou_score  # pragma: no cover
    from losses import combined_loss, dice_loss, dice_metric  # pragma: no cover


def train_model(image_dir, mask_dir, model_save_path, epochs=20, batch_size=16):
    """
    Train the Attention U-Net model.

    Args:
        image_dir: Directory containing training images
        mask_dir: Directory containing training masks
        model_save_path: Path to save trained model
        epochs: Number of training epochs
        batch_size: Batch size for training
    """

    print("=" * 60)
    print("  LIVER TUMOR LOCALIZATION — MODEL TRAINING")
    print("=" * 60)

    os.makedirs(os.path.dirname(os.path.abspath(model_save_path)), exist_ok=True)

    # ---- Load Data ----
    logger.info("[1/4] Loading dataset from %s / %s", image_dir, mask_dir)
    X, y = load_data(image_dir, mask_dir)

    if len(X) == 0:
        logger.error(
            "No data found in %s or %s. "
            "Please add CT images and masks before training.",
            image_dir, mask_dir
        )
        raise FileNotFoundError(
            f"No training data found.\n"
            f"  Images: {image_dir}\n"
            f"  Masks:  {mask_dir}\n"
            "Add CT scan images and corresponding segmentation masks, then retry."
        )

    logger.info("Loaded %d samples — Images: %s, Masks: %s", len(X), X.shape, y.shape)

    # ---- Split Data ----
    logger.info("[2/4] Splitting data into train / val / test sets…")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)

    # ---- Build Model ----
    logger.info("[3/4] Building Attention U-Net…")
    model = build_attention_unet(input_size=(128, 128, 1))

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss=combined_loss,
        metrics=["accuracy", dice_metric],
    )
    model.summary()

    # ---- Callbacks ----
    callbacks = [
        ModelCheckpoint(
            model_save_path,
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            mode="min",
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # ---- Train ----
    logger.info("[4/4] Training for up to %d epochs (batch_size=%d)…", epochs, batch_size)
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1,
    )

    # ---- Evaluate ----
    logger.info("Evaluating on test set…")
    test_loss, test_acc, test_dice = model.evaluate(X_test, y_test, verbose=0)

    y_pred = model.predict(X_test)
    dice_scores = [dice_coefficient(y_test[i], y_pred[i]) for i in range(len(X_test))]
    iou_scores  = [iou_score(y_test[i], y_pred[i])        for i in range(len(X_test))]

    print("\n" + "=" * 60)
    print("  TEST SET RESULTS")
    print("=" * 60)
    print(f"  Loss:        {test_loss:.4f}")
    print(f"  Accuracy:    {test_acc:.4f}")
    print(f"  Dice Score:  {np.mean(dice_scores):.4f}")
    print(f"  IoU Score:   {np.mean(iou_scores):.4f}")
    print("=" * 60)

    # ---- Plot Training History ----
    _plot_history(history, model_save_path)

    # ---- Save Segmentation Example ----
    _save_example(X_test, y_test, y_pred, model_save_path)

    logger.info("Training complete. Model saved to %s (%.2f MB)",
                model_save_path,
                os.path.getsize(model_save_path) / (1024 * 1024))

    return model, history


def _plot_history(history, model_save_path):
    """Save loss/accuracy/dice training curves."""
    save_dir = os.path.dirname(os.path.abspath(model_save_path))
    has_dice = "dice_metric" in history.history

    n_plots = 3 if has_dice else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 5))

    # Loss
    axes[0].plot(history.history["loss"],     label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].legend(); axes[0].grid(True)

    # Accuracy
    axes[1].plot(history.history["accuracy"],     label="Train Acc")
    axes[1].plot(history.history["val_accuracy"], label="Val Acc")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy")
    axes[1].legend(); axes[1].grid(True)

    # Dice
    if has_dice:
        axes[2].plot(history.history["dice_metric"],     label="Train Dice")
        axes[2].plot(history.history["val_dice_metric"], label="Val Dice")
        axes[2].set_title("Dice Score")
        axes[2].set_xlabel("Epoch"); axes[2].set_ylabel("Dice")
        axes[2].legend(); axes[2].grid(True)

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Training plot saved to %s", path)


def _save_example(X_test, y_test, y_pred, model_save_path):
    """Save a side-by-side example of CT / ground truth / prediction."""
    save_dir = os.path.dirname(os.path.abspath(model_save_path))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(X_test[0].squeeze(), cmap="gray");   axes[0].set_title("Original CT"); axes[0].axis("off")
    axes[1].imshow(y_test[0].squeeze(), cmap="gray");   axes[1].set_title("Ground Truth"); axes[1].axis("off")
    axes[2].imshow(y_pred[0].squeeze(), cmap="hot");    axes[2].set_title("Prediction");  axes[2].axis("off")
    plt.tight_layout()
    path = os.path.join(save_dir, "segmentation_example.png")
    plt.savefig(path, dpi=120)
    plt.close()
    logger.info("Example segmentation saved to %s", path)


if __name__ == "__main__":
    BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    IMAGE_DIR       = os.path.join(BASE, "dataset", "images")
    MASK_DIR        = os.path.join(BASE, "dataset", "masks")
    MODEL_SAVE_PATH = os.path.join(BASE, "model", "model.h5")
    EPOCHS          = 20
    BATCH_SIZE      = 16

    train_model(IMAGE_DIR, MASK_DIR, MODEL_SAVE_PATH, EPOCHS, BATCH_SIZE)
