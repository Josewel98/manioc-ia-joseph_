import json
import numpy as np
from src.config import CLASSES, KB_PATH

def load_kb(path=KB_PATH):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

KB = load_kb()

def decide(probs, classes=CLASSES, kb=KB, t_high=0.80, t_low=0.55):
    """
    Applique la règle de décision à seuils sur les 5 probabilités.
    - p_max >= t_high : diagnostic confirmé + fiche traitement complète
    - t_low <= p_max < t_high : diagnostic probable + 2e hypothèse
    - p_max < t_low : rejet (incertain) + demande de reprise de photo
    """
    order = np.argsort(probs)[::-1]
    top, second = int(order[0]), int(order[1])
    p = float(probs[top])

    if p < t_low:
        return {
            "statut": "incertain",
            "confiance": p,
            "message": (
                "Photo difficile à analyser. Reprenez une feuille entière, "
                "à la lumière du jour, sans ombre ni flou."
            ),
        }

    res = {
        "statut": "confirme" if p >= t_high else "probable",
        "classe": classes[top],
        "confiance": p,
        "fiche": kb.get(classes[top]),
    }

    if res["statut"] == "probable":
        res["alternative"] = {
            "classe": classes[second],
            "confiance": float(probs[second]),
        }
        res["message"] = "Diagnostic probable — faites confirmer par un agent agricole."

    return res

if __name__ == "__main__":
    # Exécution des 3 tests unitaires imposés par le Sprint 3
    assert decide(np.array([0.02, 0.03, 0.05, 0.85, 0.05]))["statut"] == "confirme"
    assert decide(np.array([0.05, 0.30, 0.02, 0.60, 0.03]))["statut"] == "probable"
    assert decide(np.array([0.20, 0.25, 0.15, 0.30, 0.10]))["statut"] == "incertain"
    print("Succès : les 3 tests unitaires de decision.py sont validés !")