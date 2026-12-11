import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from tensorflow import keras

def gradcam(model, img):
    """
    Calcule la carte Grad-CAM pour une image (224, 224, 3) dans la plage 0..255.
    Retourne (carte 7x7 normalisée entre 0 et 1, indice de la classe prédite).
    """
    # Récupération du backbone imbriqué (MobileNetV2 ou EfficientNetB0)
    base = [l for l in model.layers if isinstance(l, keras.Model)][0]
    x = tf.convert_to_tensor(img[None].astype("float32"))

    # MobileNetV2 attend une normalisation -1..1 (EfficientNet l'intègre déjà)
    if "mobilenet" in base.name.lower():
        x = keras.applications.mobilenet_v2.preprocess_input(x)

    with tf.GradientTape() as tape:
        fmap = base(x, training=False)          # (1, 7, 7, C)
        tape.watch(fmap)
        h = model.get_layer("gap")(fmap)
        preds = model.get_layer("head")(h)
        cls = int(tf.argmax(preds[0]))
        score = preds[:, cls]

    grads = tape.gradient(score, fmap)
    weights = tf.reduce_mean(grads, axis=(1, 2))
    cam = tf.nn.relu(tf.reduce_sum(fmap * weights[:, None, None, :], axis=-1))[0]
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy(), cls

def overlay(img, cam, alpha=0.4, save_path=None):
    """Superpose la carte de chaleur Grad-CAM sur l'image originale."""
    heat = tf.image.resize(cam[..., None], img.shape[:2]).numpy()[..., 0]
    plt.figure(figsize=(5, 5))
    plt.imshow(img.astype("uint8"))
    plt.imshow(heat, cmap="jet", alpha=alpha)
    plt.axis("off")
    if save_path:
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()