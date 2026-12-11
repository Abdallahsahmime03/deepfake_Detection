"""Model definitions: a custom CNN and a pre-trained EfficientNetB0 for comparison."""
import keras
from keras import layers


FILTERS = [32, 64, 128, 256, 256]


def build_cnn(img_size=192):
    """Custom CNN as described in the specification:
    feature extractor = stacked [Conv2D + ReLU] x2 + MaxPooling blocks,
    classifier = Flatten + Dense + Dropout + Dense(sigmoid)."""
    # Same architecture and layer names as notebooks/train_cnn_colab.ipynb.
    # 5 blocks: at 192 px the last feature map is 6x6x256, so Flatten gives 9 216 values.
    inputs = keras.Input((img_size, img_size, 3), name="input")
    x = layers.Rescaling(1.0 / 255, name="rescaling")(inputs)
    for b, filters in enumerate(FILTERS, start=1):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{b}_conv1")(x)
        x = layers.BatchNormalization(name=f"block{b}_bn1")(x)
        x = layers.Activation("relu", name=f"block{b}_relu1")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"block{b}_conv2")(x)
        x = layers.BatchNormalization(name=f"block{b}_bn2")(x)
        x = layers.Activation("relu", name="last_conv" if b == len(FILTERS) else f"block{b}_relu2")(x)
        x = layers.MaxPooling2D(2, name=f"block{b}_pool")(x)
    x = layers.Flatten(name="flatten")(x)
    x = layers.Dropout(0.5, name="dropout1")(x)
    x = layers.Dense(256, activation="relu", name="dense")(x)
    x = layers.Dropout(0.5, name="dropout2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


def build_efficientnet(img_size=224):
    """EfficientNetB0 pre-trained on ImageNet (transfer learning).
    Built with input_tensor so its layers are part of the outer graph,
    which makes Grad-CAM on 'top_activation' straightforward.
    Expects raw [0, 255] pixels (normalisation is built into EfficientNet)."""
    inputs = keras.Input((img_size, img_size, 3))
    base = keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                             input_tensor=inputs)
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid", dtype="float32")(x)
    model = keras.Model(inputs, outputs, name="efficientnet_b0")
    model.base_layer_names = [l.name for l in base.layers]
    return model


def set_backbone_trainable(model, trainable, base_layer_names):
    """Freeze/unfreeze the pre-trained backbone (BatchNorm always stays frozen)."""
    names = set(base_layer_names)
    for layer in model.layers:
        if layer.name in names:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False
            else:
                layer.trainable = trainable


GRADCAM_LAYER = {"custom_cnn": "last_conv", "efficientnet_b0": "top_activation"}


def build_model(name, img_size):
    if name == "cnn":
        return build_cnn(img_size)
    if name == "efficientnet":
        return build_efficientnet(img_size)
    raise ValueError(name)
