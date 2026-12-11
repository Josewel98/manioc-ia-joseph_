import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)
from src.config import CLASSES

def evaluate_model(model, ds):
    """Évalue un modèle Keras sur un dataset non mélangé (ordre stable)."""
    y_true = np.concatenate([y.numpy() for _, y in ds])
    probs = model.predict(ds, verbose=0)
    y_pred = probs.argmax(axis=1)

    scores = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
    }
    return scores, y_true, probs

def plot_confusion(y_true, probs, save_path="reports/figures/confusion_test.png"):
    """Affiche le rapport par classe et sauvegarde la matrice de confusion normalisée."""
    y_pred = probs.argmax(axis=1)
    print("\n--- Rapport de classification par classe ---")
    print(classification_report(y_true, y_pred, target_names=CLASSES, digits=3))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=CLASSES,
        normalize="true",
        values_format=".2f",
        cmap="Blues",
        ax=ax
    )
    plt.title("Matrice de confusion normalisée")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Matrice sauvegardée dans {save_path}")

def compute_coverage_accuracy(y_true, probs):
    """Calcule la courbe couverture / exactitude sur le jeu de validation."""
    pmax = probs.max(axis=1)
    ypred = probs.argmax(axis=1)
    rows = []
    for t in np.arange(0.30, 0.96, 0.05):
        keep = pmax >= t
        cov = float(keep.mean())
        acc = float((ypred[keep] == y_true[keep]).mean()) if keep.any() else np.nan
        rows.append((round(float(t), 2), round(cov, 4), round(acc, 4)))
    return pd.DataFrame(rows, columns=["seuil", "couverture", "exactitude_sur_couverts"])