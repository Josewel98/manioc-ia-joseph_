import sys
import pathlib

# Permet d'importer les modules depuis src/
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1]))

import streamlit as st
import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from tensorflow import keras
from PIL import Image

from src.config import CLASSES, IMG_SIZE, MODEL_BEST_PATH
from src.decision import decide
from src.gradcam import gradcam

st.set_page_config(page_title="Manioc-IA", page_icon="🌱", layout="centered")

@st.cache_resource
def load_model():
    return keras.models.load_model(MODEL_BEST_PATH)

st.title("🌱 Manioc-IA — Diagnostic des feuilles de manioc")
st.caption("Outil d'aide à la décision. Il ne remplace pas l'avis d'un agent agricole.")

# Vérification de la présence du modèle entraîné
if not pathlib.Path(MODEL_BEST_PATH).exists():
    st.warning(
        f"Aucun modèle entraîné trouvé à l'emplacement `{MODEL_BEST_PATH}`. "
        "Entraînez d'abord votre modèle (Sprint 1/2) pour activer la prédiction."
    )
    st.stop()

model = load_model()

src = st.radio(
    "Source de la photo",
    ["Importer une image", "Prendre une photo"],
    horizontal=True
)

file = (
    st.file_uploader("Photo de feuille", type=["jpg", "jpeg", "png"])
    if src == "Importer une image"
    else st.camera_input("Photographiez une feuille entière")
)

if file:
    img = Image.open(file).convert("RGB")
    arr = np.array(img.resize((IMG_SIZE, IMG_SIZE)), dtype="float32")

    probs = model.predict(arr[None], verbose=0)[0]
    res = decide(probs)

    col1, col2 = st.columns(2)
    col1.image(img, caption="Photo analysée", use_container_width=True)

    if res["statut"] == "incertain":
        st.warning(res["message"])
    else:
        fiche = res["fiche"]
        banner = st.success if res["statut"] == "confirme" else st.info
        banner(f"**{fiche['nom']}** — confiance {res['confiance']:.0%}")

        if res["statut"] == "probable":
            alt = res["alternative"]
            st.write(f"Autre hypothèse : **{alt['classe']}** ({alt['confiance']:.0%}). {res['message']}")

        # Calcul et superposition de la carte Grad-CAM
        cam, _ = gradcam(model, arr)
        heat = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE)).numpy()[..., 0]
        mix = 0.6 * (arr / 255.0) + 0.4 * colormaps["jet"](heat)[..., :3]
        col2.image(
            np.clip(mix, 0, 1),
            caption="Zones déterminantes (Grad-CAM)",
            use_container_width=True
        )

        if fiche.get("curable") is False:
            st.error("Maladie sans traitement curatif — priorité à l'arrachage et à la prévention.")

        st.subheader("Que faire maintenant ?")
        for action in fiche["actions_immediates"]:
            st.markdown(f"- {action}")

        st.subheader("Prévention")
        for prev in fiche["prevention"]:
            st.markdown(f"- {prev}")

        st.caption(f"Contact : {fiche['contact']} | Sources : {', '.join(fiche['sources'])}")

    with st.expander("Détail des probabilités"):
        st.bar_chart({c: float(p) for c, p in zip(CLASSES, probs)})