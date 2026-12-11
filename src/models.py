import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.config import IMG_SIZE

def build_baseline(n_classes=5):
    """Modèle CNN de référence entraîné de zéro (Sprint 1 - E01)."""
    model = keras.Sequential([
        layers.Input((IMG_SIZE, IMG_SIZE, 3)),
        layers.Rescaling(1.0 / 255.0),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(),
        layers.GlobalAveragePooling2D(),
        layers.Dropout(0.3),
        layers.Dense(n_classes, activation="softmax"),
    ], name="baseline_cnn")

    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def build_transfer(backbone="mobilenetv2", n_classes=5, dropout=0.3):
    """Construit le modèle en Phase A (backbone gelé) pour MobileNetV2 ou EfficientNetB0."""
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 3))  # pixels attendus dans 0..255

    if backbone == "mobilenetv2":
        x = keras.applications.mobilenet_v2.preprocess_input(inp)
        base = keras.applications.MobileNetV2(
            include_top=False,
            weights="imagenet",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
    elif backbone == "efficientnetb0":
        x = inp  # EfficientNetB0 intègre sa propre couche de normalisation
        base = keras.applications.EfficientNetB0(
            include_top=False,
            weights="imagenet",
            input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
    else:
        raise ValueError("Backbone non supporté : choisir 'mobilenetv2' ou 'efficientnetb0'.")

    base.trainable = False  # Phase A : extraction de caractéristiques
    x = base(x, training=False)  # Maintient BatchNorm en mode inférence
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(dropout, name="drop")(x)
    out = layers.Dense(n_classes, activation="softmax", name="head")(x)

    model = keras.Model(inp, out, name=f"manioc_{backbone}")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model, base

def unfreeze_for_finetuning(model, base, n_layers=30, lr=1e-5):
    """Passe le modèle en Phase B : dégèle les n dernières couches hors BatchNorm."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False  # Toujours garder BatchNorm gelées

    model.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model