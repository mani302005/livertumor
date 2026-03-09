"""
Shared loss functions for Liver Tumor Segmentation model.
Import these from both train.py and app.py to avoid duplication.
"""

# These are only usable when TensorFlow is available
TENSORFLOW_AVAILABLE = False
try:
    from tensorflow import keras
    TENSORFLOW_AVAILABLE = True
except ImportError:
    keras = None


def dice_loss(y_true, y_pred):
    """
    Custom Dice loss function for segmentation training.

    Args:
        y_true: Ground truth mask tensor
        y_pred: Predicted mask tensor

    Returns:
        Scalar Dice loss value (1 - Dice coefficient)
    """
    if not TENSORFLOW_AVAILABLE or keras is None:
        raise RuntimeError("TensorFlow/Keras required for dice_loss")

    smooth = 1e-5
    y_true_flat = keras.backend.flatten(y_true)
    y_pred_flat = keras.backend.flatten(y_pred)
    intersection = keras.backend.sum(y_true_flat * y_pred_flat)
    union = keras.backend.sum(y_true_flat) + keras.backend.sum(y_pred_flat)
    return 1 - ((2 * intersection + smooth) / (union + smooth))


def combined_loss(y_true, y_pred):
    """
    Combined Binary Crossentropy + Dice Loss (50/50 weighting).

    Args:
        y_true: Ground truth mask tensor
        y_pred: Predicted mask tensor

    Returns:
        Scalar combined loss value
    """
    if not TENSORFLOW_AVAILABLE or keras is None:
        raise RuntimeError("TensorFlow/Keras required for combined_loss")

    bce = keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return 0.5 * bce + 0.5 * dice


def dice_metric(y_true, y_pred):
    """
    Dice coefficient as a Keras training metric.

    Args:
        y_true: Ground truth mask tensor
        y_pred: Predicted mask tensor

    Returns:
        Scalar Dice coefficient value (higher = better)
    """
    if not TENSORFLOW_AVAILABLE or keras is None:
        raise RuntimeError("TensorFlow/Keras required for dice_metric")

    smooth = 1e-5
    y_true_flat = keras.backend.flatten(y_true)
    y_pred_flat = keras.backend.flatten(y_pred)
    intersection = keras.backend.sum(y_true_flat * y_pred_flat)
    union = keras.backend.sum(y_true_flat) + keras.backend.sum(y_pred_flat)
    return (2.0 * intersection + smooth) / (union + smooth)
