"""Fonctions communes à l'entraînement final, à l'évaluation finale et à l'application.

Tout ce qui touche au traitement d'une page (OCR, réduction de l'image, comptage des mots,
règle de routage) est défini ICI, une seule fois, pour que l'application fasse exactement
la même chose que les expériences décrites dans le rapport.
"""
import json
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

TAILLE_PAGE = 1025      # les pages de DocLayNet sont des carrés de 1025 x 1025 pixels
TAILLE_CNN = 224        # taille d'entrée du CNN (niveaux de gris)
MOYENNE, ECART = 0.449, 0.226
SEUIL_DEFAUT = 10       # seuil de routage retenu par la validation croisée
LANGUE_OCR = "eng"
SEUIL_CONFIANCE = 0.60  # en dessous, l'application signale « à vérifier » (indicatif, non calibré)

LIBELLES = {
    "financial_reports": "Rapport financier",
    "government_tenders": "Appel d'offres public",
    "laws_and_regulations": "Texte juridique ou réglementaire",
    "manuals": "Manuel technique",
    "patents": "Brevet",
    "scientific_articles": "Article scientifique",
}

_MOTS = re.compile(r"[^\W\d_]{3,}")   # suites d'au moins 3 lettres (même définition que routage.py)


def libelle(classe):
    return LIBELLES.get(classe, classe)


def compter_mots(texte):
    """Nombre de « mots » (suites d'au moins 3 lettres) lus par l'OCR."""
    return len(_MOTS.findall(texte))


# ----------------------------------------------------------------------------- images
def ouvrir_image(source):
    """Ouvre une image (chemin ou fichier) en RGB, orientation EXIF corrigée, fond blanc."""
    img = ImageOps.exif_transpose(Image.open(source))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        fond = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(fond, img)
    return img.convert("RGB")


def page_normalisee(img):
    """Reproduit le format du jeu de données : page écrasée en carré de 1025 x 1025."""
    return img.resize((TAILLE_PAGE, TAILLE_PAGE), Image.Resampling.LANCZOS)


def entree_cnn(page):
    """Image 224 x 224 en niveaux de gris (uint8), comme dans prepare_images.py."""
    g = page.convert("L").resize((TAILLE_CNN, TAILLE_CNN), Image.Resampling.BILINEAR)
    return np.array(g, dtype=np.uint8)


def lire_texte(img, langue=LANGUE_OCR):
    import pytesseract
    return pytesseract.image_to_string(img, lang=langue)


# ----------------------------------------------------------------------------- PDF
def nombre_pages_pdf(octets):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(octets)
    try:
        return len(pdf)
    finally:
        pdf.close()


def rendre_pages_pdf(octets, indices, echelle=2.0):
    """Convertit des pages d'un PDF (indices à partir de 0) en images RGB."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(octets)
    try:
        return [pdf[i].render(scale=echelle).to_pil().convert("RGB") for i in indices]
    finally:
        pdf.close()


# ----------------------------------------------------------------------------- CNN
def choisir_appareil():
    import torch
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def construire_resnet(n_classes, pretrained=False):
    """ResNet-18 adapté aux images en niveaux de gris (1 canal)."""
    import torch.nn as nn
    from torchvision import models
    poids = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=poids)
    w = model.conv1.weight.data.sum(dim=1, keepdim=True)
    model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    model.conv1.weight.data = w
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def probas_cnn(model, X, appareil, lot=64):
    """Probabilités (softmax) du CNN pour un tableau uint8 de forme (N, 224, 224)."""
    import torch
    model.eval()
    sorties = []
    with torch.no_grad():
        for i in range(0, len(X), lot):
            x = (torch.from_numpy(X[i:i + lot]).unsqueeze(1).float()
                 .div(255).sub(MOYENNE).div(ECART).to(appareil))
            sorties.append(torch.softmax(model(x), dim=1).cpu().numpy())
    return np.concatenate(sorties)


# ----------------------------------------------------------------------------- artefacts
def charger_artefacts(dossier):
    """Charge la baseline (obligatoire) et le CNN (facultatif) entraînés par train_final.py."""
    import joblib
    dossier = Path(dossier)
    chemin_cfg, chemin_base = dossier / "config.json", dossier / "baseline.joblib"
    if not chemin_cfg.exists() or not chemin_base.exists():
        raise FileNotFoundError(f"Modèles introuvables dans {dossier}")
    config = json.loads(chemin_cfg.read_text())
    classes = config["classes"]
    paquet = joblib.load(chemin_base)
    if list(paquet["clf"].classes_) != classes:
        raise ValueError("L'ordre des classes de la baseline ne correspond pas à config.json")
    art = {"config": config, "classes": classes, "vectorizer": paquet["vectorizer"],
           "clf": paquet["clf"], "cnn": None, "appareil": None, "seed_cnn": None, "avertissement": None}
    for graine in config.get("cnn_seeds", []):
        chemin = dossier / f"cnn_seed{graine}.pt"
        if not chemin.exists():
            continue
        try:
            import torch
        except ImportError:
            art["avertissement"] = "PyTorch n'est pas installé : le CNN est désactivé (baseline seule)."
            break
        model = construire_resnet(len(classes))
        model.load_state_dict(torch.load(chemin, map_location="cpu"))
        appareil = choisir_appareil()
        art.update(cnn=model.to(appareil).eval(), appareil=appareil, seed_cnn=graine)
        break
    if art["cnn"] is None and art["avertissement"] is None:
        art["avertissement"] = "Aucun modèle CNN trouvé : la baseline texte est utilisée seule."
    return art


# ----------------------------------------------------------------------------- analyse d'une page
def analyser(img, art, ocr_fidele=True):
    """Calcule le texte OCR et les probabilités des deux modèles pour une page (image RGB)."""
    page = page_normalisee(img)
    t0 = time.time()
    texte = lire_texte(page if ocr_fidele else img)
    t_ocr = time.time() - t0
    p_base = art["clf"].predict_proba(art["vectorizer"].transform([texte]))[0]
    p_cnn, t_cnn = None, 0.0
    if art["cnn"] is not None:
        t1 = time.time()
        p_cnn = probas_cnn(art["cnn"], entree_cnn(page)[None], art["appareil"])[0]
        t_cnn = time.time() - t1
    return {"texte": texte, "n_ocr": compter_mots(texte), "p_base": p_base, "p_cnn": p_cnn,
            "secondes_ocr": t_ocr, "secondes_cnn": t_cnn}


def decider(res, classes, seuil):
    """Règle de routage validée : peu de texte lu -> CNN (image), sinon baseline (texte)."""
    n = res["n_ocr"]
    pred_base = classes[int(np.argmax(res["p_base"]))]
    pred_cnn = classes[int(np.argmax(res["p_cnn"]))] if res["p_cnn"] is not None else None
    if res["p_cnn"] is not None and n < seuil:
        modele, p = "cnn", res["p_cnn"]
        raison = (f"L'OCR n'a lu que {n} mot(s), soit moins que le seuil de {seuil} : la page contient "
                  f"trop peu de texte exploitable, donc la décision s'appuie sur son aspect visuel (CNN).")
    else:
        modele, p = "baseline", res["p_base"]
        if res["p_cnn"] is None:
            raison = "Seule la baseline texte est disponible."
        else:
            raison = (f"L'OCR a lu {n} mot(s), soit au moins le seuil de {seuil} : "
                      f"la décision s'appuie sur le texte (TF-IDF et régression logistique).")
    i = int(np.argmax(p))
    return {"classe": classes[i], "confiance": float(p[i]), "modele": modele, "raison": raison,
            "probas": {c: float(v) for c, v in zip(classes, p)},
            "pred_base": pred_base, "pred_cnn": pred_cnn,
            "conf_base": float(np.max(res["p_base"])),
            "conf_cnn": float(np.max(res["p_cnn"])) if res["p_cnn"] is not None else None}
