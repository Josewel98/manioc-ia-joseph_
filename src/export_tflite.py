import os
import time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import f1_score

from src.config import MODEL_BEST_PATH
from src.data import make_splits, make_ds
from src.evaluate import evaluate_model

def export_models(val_ds):
    """Exporte models/best.keras vers SavedModel, TFLite float32 et TFLite INT8."""
    print("Chargement du meilleur modèle Keras...")
    model = keras.models.load_model(MODEL_BEST_PATH)
    model.export("models/savedmodel")

    # 1. Export TFLite float32 (référence)
    conv_fp32 = tf.lite.TFLiteConverter.from_saved_model("models/savedmodel")
    with open("models/manioc_fp32.tflite", "wb") as f:
        f.write(conv_fp32.convert())
    print("Export TFLite float32 terminé : models/manioc_fp32.tflite")

    # 2. Export TFLite INT8 complet avec jeu représentatif
    def representative_dataset():
        for x, _ in val_ds.take(50):  # ~1600 images de calibrage (pixels 0..255)
            for i in range(x.shape[0]):
                yield [x[i : i + 1].numpy().astype("float32")]

    conv_int8 = tf.lite.TFLiteConverter.from_saved_model("models/savedmodel")
    conv_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    conv_int8.representative_dataset = representative_dataset
    conv_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv_int8.inference_input_type = tf.uint8
    conv_int8.inference_output_type = tf.uint8

    with open("models/manioc_int8.tflite", "wb") as f:
        f.write(conv_int8.convert())
    print("Export TFLite INT8 terminé : models/manioc_int8.tflite")

def benchmark_tflite(tflite_path, test_images, y_true):
    """Mesure la taille sur disque, le F1-macro et la latence moyenne par image."""
    size_mb = os.path.getsize(tflite_path) / (1024 * 1024)
    interpreter = tf.lite.Interpreter(model_path=tflite_path, num_threads=1)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    preds, latencies = [], []

    # Chauffe (warm-up) sur 10 images
    for img in test_images[:10]:
        x = img[None].astype(np.float32)
        if inp["dtype"] == np.uint8:
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s + z), 0, 255).astype(np.uint8)
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()

    # Mesure réelle
    for img in test_images:
        t0 = time.perf_counter()
        x = img[None].astype(np.float32)
        if inp["dtype"] == np.uint8:
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s + z), 0, 255).astype(np.uint8)
        interpreter.set_tensor(inp["index"], x)
        interpreter.invoke()
        y = interpreter.get_tensor(out["index"])[0].astype(np.float32)
        if out["dtype"] == np.uint8:
            s, z = out["quantization"]
            y = (y - z) * s
        latencies.append((time.perf_counter() - t0) * 1000.0)
        preds.append(int(np.argmax(y)))

    return {
        "Taille (Mo)": round(size_mb, 2),
        "F1-macro test": round(float(f1_score(y_true, preds, average="macro")), 4),
        "Latence / image (ms)": round(float(np.mean(latencies)), 2),
    }

if __name__ == "__main__":
    splits = make_splits()
    val_ds = make_ds(splits[splits["split"] == "val"], shuffle=False)
    test_ds = make_ds(splits[splits["split"] == "test"], shuffle=False)

    export_models(val_ds)

    # Extraction des images et labels de test en mémoire pour le benchmark
    test_imgs = np.concatenate([x.numpy() for x, _ in test_ds], axis=0)
    y_test = np.concatenate([y.numpy() for _, y in test_ds], axis=0)

    # Benchmark Keras (.keras)
    keras_model = keras.models.load_model(MODEL_BEST_PATH)
    t0 = time.perf_counter()
    scores_k, _, _ = evaluate_model(keras_model, test_ds)
    lat_k = ((time.perf_counter() - t0) / len(y_test)) * 1000.0

    rows = [
        {
            "Modèle": "Keras (.keras)",
            "Taille (Mo)": round(os.path.getsize(MODEL_BEST_PATH) / (1024 * 1024), 2),
            "F1-macro test": scores_k["f1_macro"],
            "Latence / image (ms)": round(lat_k, 2),
        },
        {"Modèle": "TFLite float32", **benchmark_tflite("models/manioc_fp32.tflite", test_imgs, y_test)},
        {"Modèle": "TFLite INT8", **benchmark_tflite("models/manioc_int8.tflite", test_imgs, y_test)},
    ]

    df_res = pd.DataFrame(rows)
    print("\n=== RÉSULTATS BENCHMARK (PARCOURS JOSEPH) ===")
    print(df_res.to_string(index=False))
    df_res.to_csv("reports/benchmark_tflite.csv", index=False)