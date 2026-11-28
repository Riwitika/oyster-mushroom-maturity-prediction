"""
MobileNetV3-Small Classifier Architecture for Oyster Mushroom Maturity Prediction.

Predicts binary maturity (Immature vs Mature) exclusively from RGB crop images.
"""

from typing import Tuple
import keras
from keras import layers


def build_mobilenetv3_model(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 2,
    dropout_rate: float = 0.2,
    dense_units: int = 64,
    freeze_backbone: bool = True,
) -> keras.Model:
    """
    Build MobileNetV3-Small transfer learning classifier.

    Args:
        input_shape: Image input dimensions (height, width, channels).
        num_classes: Number of target classes (default 2: Immature, Mature).
        dropout_rate: Dropout probability for regularization.
        dense_units: Number of neurons in intermediate dense projection.
        freeze_backbone: Whether to freeze base backbone weights initially.

    Returns:
        Compiled or uncompiled keras.Model.
    """
    # Load pretrained MobileNetV3-Small backbone without top classification head
    backbone = keras.applications.MobileNetV3Small(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
        pooling=None,
    )
    backbone.trainable = not freeze_backbone

    # Define model inputs and forward flow
    inputs = keras.Input(shape=input_shape, name="image_input")
    x = backbone(inputs, training=not freeze_backbone)
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate, name="top_dropout")(x)
    x = layers.Dense(dense_units, activation="relu", name="fc_projection")(x)
    x = layers.Dropout(dropout_rate, name="fc_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="maturity_output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="OysterMushroom_MobileNetV3Small")
    return model


def unfreeze_top_layers(
    model: keras.Model,
    unfreeze_layers: int = 30,
) -> keras.Model:
    """
    Unfreeze top convolutional layers of MobileNetV3 for fine-tuning.
    Freezes BatchNormalization layers to maintain stable mean/variance statistics.

    Args:
        model: OysterMushroom_MobileNetV3Small model instance.
        unfreeze_layers: Number of top layers in backbone to set as trainable.

    Returns:
        Modified model with top backbone layers trainable.
    """
    # Locate backbone layer
    backbone = None
    for layer in model.layers:
        if "mobilenetv3" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        raise ValueError("Could not find MobileNetV3 backbone layer in the model.")

    backbone.trainable = True

    # Freeze earlier layers, unfreeze later layers
    total_backbone_layers = len(backbone.layers)
    freeze_until = max(0, total_backbone_layers - unfreeze_layers)

    for i, layer in enumerate(backbone.layers):
        if i < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return model


def compile_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.05,
) -> keras.Model:
    """Compile model with Adam optimizer, Categorical Crossentropy, and metrics."""
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    metrics = [
        keras.metrics.CategoricalAccuracy(name="accuracy"),
        keras.metrics.AUC(name="auc"),
    ]
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model
