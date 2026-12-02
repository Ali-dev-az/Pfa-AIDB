"""Entraînement final : baseline TF-IDF + CNN ResNet-18 sur train + val réunis.

Le jeu de TEST n'est PAS utilisé ici (il sert uniquement à evaluation_finale.py).
Les modèles sont enregistrés dans models/ et sont ceux utilisés par l'application.

Usage :
    python train_final.py 0            # baseline + CNN graine 0 (environ 10 minutes)
    python train_final.py 0 1 2        # trois graines de CNN (environ 30 minutes)
"""
import datetime
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

import pipeline as P

DOSSIER = Path("models")
BATCH, LR = 32, 3e-4

args = sys.argv[1:]
EPOCHS = 8                       # fixé à l'avance, comme dans les expériences de validation croisée
IMAGENET = True                  # poids pré-entraînés (désactivé seulement pour les tests automatiques)
graines = []
i = 0
while i < len(args):
    if args[i] == "--epochs":
        EPOCHS = int(args[i + 1]); i += 2
    elif args[i] == "--sans-imagenet":
        IMAGENET = False; i += 1
    else:
        graines.append(int(args[i])); i += 1
graines = graines or [0]
DOSSIER.mkdir(exist_ok=True)
appareil = P.choisir_appareil()

# ------------------------------------------------------------------ données (train + val)
X = np.concatenate([np.load("data/images_224_train.npy"), np.load("data/images_224_val.npy")])
meta = pd.concat([pd.read_csv("data/meta_train.csv").assign(split="train"),
                  pd.read_csv("data/meta_val.csv").assign(split="val")], ignore_index=True)
assert len(X) == len(meta), "images et métadonnées désalignées"
meta["texte"] = [(Path("data/ocr_texts") / s / (Path(p).stem + ".txt")).read_text(errors="ignore")
                 for p, s in zip(meta["image"], meta["split"])]
classes = sorted(meta["doc_category"].unique())
y = meta["doc_category"].map({c: k for k, c in enumerate(classes)}).values
print(f"Pages : {len(meta)} | documents : {meta['doc_name'].nunique()} | classes : {len(classes)}"
      f" | appareil : {appareil}", flush=True)

# ------------------------------------------------------------------ baseline
t0 = time.time()
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
clf.fit(vec.fit_transform(meta["texte"]), meta["doc_category"])
assert list(clf.classes_) == classes
joblib.dump({"vectorizer": vec, "clf": clf}, DOSSIER / "baseline.joblib")
print(f"Baseline entraînée et enregistrée ({time.time() - t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ CNN
aug = v2.RandomAffine(degrees=2, translate=(0.02, 0.02), fill=255)


class Pages(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = aug(torch.from_numpy(self.X[i]).unsqueeze(0))
        return (x.float() / 255 - P.MOYENNE) / P.ECART, int(self.y[i])


def entrainer(graine):
    torch.manual_seed(graine)
    np.random.seed(graine)
    model = P.construire_resnet(len(classes), pretrained=IMAGENET).to(appareil)
    comptes = np.bincount(y, minlength=len(classes))
    poids = torch.tensor(len(y) / (len(classes) * comptes), dtype=torch.float32).to(appareil)
    perte = nn.CrossEntropyLoss(weight=poids)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    loader = DataLoader(Pages(X, y), batch_size=BATCH, shuffle=True, num_workers=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(loader))
    debut = time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(appareil), yb.to(appareil)
            opt.zero_grad()
            l = perte(model(xb), yb)
            l.backward()
            opt.step()
            sched.step()
            total += l.item()
        print(f"  graine {graine} | époque {ep}/{EPOCHS} | perte = {total / len(loader):.3f}"
              f" | {time.time() - debut:.0f}s", flush=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, DOSSIER / f"cnn_seed{graine}.pt")


chemin_cfg = DOSSIER / "config.json"
ancienne = json.loads(chemin_cfg.read_text()) if chemin_cfg.exists() else {}
graines_connues = set(ancienne.get("cnn_seeds", []))
for g in graines:
    print(f"\n=== CNN, graine {g} ===", flush=True)
    entrainer(g)
    graines_connues.add(g)
    config = {
        "classes": classes, "route_threshold": P.SEUIL_DEFAUT, "cnn_seeds": sorted(graines_connues),
        "image_size": P.TAILLE_CNN, "page_size": P.TAILLE_PAGE, "mean": P.MOYENNE, "std": P.ECART,
        "ocr_lang": P.LANGUE_OCR, "epochs": EPOCHS, "trained_on": "train+val",
        "n_pages": int(len(meta)), "n_documents": int(meta["doc_name"].nunique()),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
        "torch": torch.__version__,
    }
    chemin_cfg.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(f"Graine {g} enregistrée : models/cnn_seed{g}.pt", flush=True)

print("\nTerminé. Lancez l'application avec : streamlit run app.py")
print("L'évaluation finale (une seule fois) se lance avec : python evaluation_finale.py")
