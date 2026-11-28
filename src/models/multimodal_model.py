"""
Multimodal Deep Learning Classifier Architecture for Oyster Mushroom Maturity Prediction.

Fuses MobileNetV3-Small visual features with a microclimate environmental MLP.
"""

from pathlib import Path
from typing import Tuple, Optional
import keras
from keras import layers


def build_multimodal_model(
    pretrained_image_model_path: Optional[str] = None,
    freeze_backbone: bool = True,
    visual_dim: int = 64,
    env_dim: int = 16,
    fusion_dim: int = 32,
    dropout_rate: float = 0.2,
    num_classes: int = 2,
    input_img_shape: Tuple[int, int, int] = (224, 224, 3),
    num_env_features: int = 11,
) -> keras.Model:
    """
    Construct dual-input Multimodal Classifier.

    Inputs:
        - image_input: (224, 224, 3) RGB crop image
        - environment_input: (11,) Standardized microclimate readings
    Output:
        - maturity_output: (2,) Softmax probabilities for [Immature, Mature]
    """
    # 1. Visual Input & Backbone
    img_input = keras.Input(shape=input_img_shape, name="image_input")

    # Reuse MobileNetV3-Small backbone
    backbone = None
    if pretrained_image_model_path and Path(pretrained_image_model_path).exists():
        try:
            image_model = keras.models.load_model(pretrained_image_model_path)
            for l in image_model.layers:
                if "mobilenetv3" in l.name.lower():
                    backbone = l
                    break
        except Exception:
            backbone = None

    if backbone is None:
        backbone = keras.applications.MobileNetV3Small(
            input_shape=input_img_shape,
            include_top=False,
            weights="imagenet",
        )

    backbone.trainable = not freeze_backbone
    x_img = backbone(img_input, training=not freeze_backbone)
    x_img = layers.GlobalAveragePooling2D(name="img_gap")(x_img)
    x_img = layers.Dropout(dropout_rate, name="img_drop")(x_img)
    x_img = layers.Dense(visual_dim, activation="relu", name="img_proj")(x_img)

    # 2. Environmental Input & MLP Branch
    env_input = keras.Input(shape=(num_env_features,), name="environment_input")
    x_env = layers.Dense(32, activation="relu", name="env_dense1")(env_input)
    x_env = layers.Dropout(dropout_rate, name="env_drop1")(x_env)
    x_env = layers.Dense(env_dim, activation="relu", name="env_dense2")(x_env)

    # 3. Multimodal Concatenation & Fusion
    fusion = layers.Concatenate(name="multimodal_fusion")([x_img, x_env])
    x_fuse = layers.Dense(fusion_dim, activation="relu", name="fusion_dense")(fusion)
    x_fuse = layers.Dropout(dropout_rate, name="fusion_drop")(x_fuse)

    # 4. Softmax Classification Output
    outputs = layers.Dense(num_classes, activation="softmax", name="maturity_output")(x_fuse)

    model = keras.Model(
        inputs=[img_input, env_input],
        outputs=outputs,
        name="Multimodal_OysterMushroom_Classifier",
    )
    return model


def unfreeze_multimodal_backbone(
    model: keras.Model,
    unfreeze_layers: int = 30,
) -> keras.Model:
    """Unfreeze top convolutional layers of MobileNetV3 backbone while freezing BatchNormalization."""
    backbone = None
    for layer in model.layers:
        if "mobilenetv3" in layer.name.lower():
            backbone = layer
            break

    if backbone is None:
        raise ValueError("Could not find MobileNetV3 backbone layer in the multimodal model.")

    backbone.trainable = True
    total_layers = len(backbone.layers)
    freeze_until = max(0, total_layers - unfreeze_layers)

    for i, layer in enumerate(backbone.layers):
        if i < freeze_until or isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return model


def compile_multimodal_model(
    model: keras.Model,
    learning_rate: float = 1e-3,
    label_smoothing: float = 0.05,
) -> keras.Model:
    """Compile model with Adam, CategoricalCrossentropy, and validation metrics."""
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    loss = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    metrics = [
        keras.metrics.CategoricalAccuracy(name="accuracy"),
        keras.metrics.AUC(name="auc"),
    ]
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics)
    return model
