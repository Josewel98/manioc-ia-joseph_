import os
import pandas as pd
import numpy as np
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight

from src.config import set_seed, MODEL_BEST_PATH
from src.data import make_splits, make_ds, get_augmentation_layer
from src.models import build_baseline, build_transfer, unfreeze_for_finetuning
from src.evaluate import evaluate_model

set_seed()
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Préparation des données (70 / 15 / 15)
splits = make_splits()
train_df = splits[splits["split"] == "train"]
val_df = splits[splits["split"] == "val"]

aug_layer = get_augmentation_layer()
train_ds_raw = make_ds(train_df, shuffle=True, augment=None)
train_ds_aug = make_ds(train_df, shuffle=True, augment=aug_layer)
val_ds = make_ds(val_df, shuffle=False)

# Calcul des poids de classes pour corriger le déséquilibre (CMD vs CBB)
weights = compute_class_weight("balanced", classes=np.arange(5), y=train_df["label"].values)
class_weight = dict(enumerate(weights))

def get_callbacks(save_path):
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7),
        keras.callbacks.ModelCheckpoint(save_path, monitor="val_loss", save_best_only=True),
    ]

journal = []
best_f1 = -1.0

def log_exp(exp_id, desc, model):
    global best_f1
    scores, _, _ = evaluate_model(model, val_ds)
    print(f"[{exp_id}] {desc} -> Val Acc: {scores['accuracy']:.4f} | Val F1-macro: {scores['f1_macro']:.4f}")
    journal.append({"id": exp_id, "configuration": desc, **scores})
    if scores["f1_macro"] > best_f1:
        best_f1 = scores["f1_macro"]
        model.save(MODEL_BEST_PATH)
        print(f"  --> Nouveau meilleur modèle sauvegardé dans {MODEL_BEST_PATH}")

# --- E01 : Baseline CNN ---
print("\n--- Démarrage E01 : Baseline CNN ---")
baseline = build_baseline()
baseline.fit(train_ds_raw, validation_data=val_ds, epochs=20, callbacks=get_callbacks("models/baseline.keras"))
log_exp("E01", "Baseline CNN de zero", baseline)

# --- E02 : MobileNetV2 gelé (sans aug, sans poids) ---
print("\n--- Démarrage E02 : MobileNetV2 gelé ---")
m_mob, base_mob = build_transfer("mobilenetv2")
m_mob.fit(train_ds_raw, validation_data=val_ds, epochs=10, callbacks=get_callbacks("models/mob_e02.keras"))
log_exp("E02", "MobileNetV2 gele brut", m_mob)

# --- E03 : MobileNetV2 gelé + augmentation ---
print("\n--- Démarrage E03 : MobileNetV2 + augmentation ---")
m_mob, base_mob = build_transfer("mobilenetv2")
m_mob.fit(train_ds_aug, validation_data=val_ds, epochs=10, callbacks=get_callbacks("models/mob_e03.keras"))
log_exp("E03", "MobileNetV2 gele + augmentation", m_mob)

# --- E04 : MobileNetV2 gelé + augmentation + poids de classes ---
print("\n--- Démarrage E04 : MobileNetV2 + poids de classes ---")
m_mob, base_mob = build_transfer("mobilenetv2")
m_mob.fit(train_ds_aug, validation_data=val_ds, epochs=10, class_weight=class_weight, callbacks=get_callbacks("models/mob_e04.keras"))
log_exp("E04", "MobileNetV2 gele + aug + class_weight", m_mob)

# --- E05 : MobileNetV2 fine-tuning (30 dernières couches) ---
print("\n--- Démarrage E05 : MobileNetV2 fine-tuning ---")
m_mob = unfreeze_for_finetuning(m_mob, base_mob, n_layers=30, lr=1e-5)
m_mob.fit(train_ds_aug, validation_data=val_ds, epochs=10, class_weight=class_weight, callbacks=get_callbacks("models/mob_e05.keras"))
log_exp("E05", "MobileNetV2 fine-tuning 30 couches", m_mob)

# --- E06 (Parcours Joseph) : EfficientNetB0 (Phase A + Phase B) ---
print("\n--- Démarrage E06 : EfficientNetB0 (Parcours Joseph) ---")
m_eff, base_eff = build_transfer("efficientnetb0")
m_eff.fit(train_ds_aug, validation_data=val_ds, epochs=10, class_weight=class_weight, callbacks=get_callbacks("models/eff_phaseA.keras"))
m_eff = unfreeze_for_finetuning(m_eff, base_eff, n_layers=30, lr=1e-5)
m_eff.fit(train_ds_aug, validation_data=val_ds, epochs=10, class_weight=class_weight, callbacks=get_callbacks("models/eff_phaseB.keras"))
log_exp("E06", "EfficientNetB0 fine-tuning 30 couches", m_eff)

# Sauvegarde du journal d'expériences
df_journal = pd.DataFrame(journal)
df_journal.to_csv("reports/experiences.csv", index=False)
print("\n=== RÉCAPITULATIF DES EXPÉRIENCES ===")
print(df_journal.to_string(index=False))