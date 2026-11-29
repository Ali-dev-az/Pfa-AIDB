import pathlib, re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

d = pd.read_csv("data/cv_oof_predictions.csv")

def n_mots_ocr(split, image):
    p = pathlib.Path("data/ocr_texts") / split / (pathlib.Path(image).stem + ".txt")
    return len(re.findall(r"[^\W\d_]{3,}", p.read_text(errors="ignore")))

d["n_ocr"] = [n_mots_ocr(s, i) for s, i in zip(d["split"], d["image"])]

def macro(df, pred, w=None):
    y = df["doc_category"].values
    return f1_score(y, pred, average="macro", labels=np.unique(y), zero_division=0, sample_weight=w)

SEUILS = [0, 10, 20, 30, 50, 75, 100, 150, 200, 300]   # 0 = toujours la baseline
d["pred_route"] = d["pred_base"]
choisis = {}
for k in sorted(d["fold"].unique()):
    tr = d[d["fold"] != k]
    best = max(SEUILS, key=lambda T: macro(tr, np.where(tr["n_ocr"] < T, tr["pred_cnn"], tr["pred_base"])))
    choisis[k] = best
    te = d["fold"] == k
    d.loc[te, "pred_route"] = np.where(d.loc[te, "n_ocr"] < best, d.loc[te, "pred_cnn"], d.loc[te, "pred_base"])

print("Seuils choisis par pli (réglés sur les 4 autres plis) :", choisis)
envoyees = d["pred_route"] != d["pred_base"]
print("Pages dont la prédiction diffère de la baseline :", int(envoyees.sum()), "sur", len(d), "\n")

y = d["doc_category"].values
d["pred_oracle"] = np.where((d["pred_base"] == y) | (d["pred_cnn"] == y), y, d["pred_base"])
print(f"{'':18s} {'macro-F1 (page)':>16s} {'macro-F1 (doc)':>15s} {'accuracy':>9s} {'erreurs':>8s}")
for nom, col in [("baseline", "pred_base"), ("CNN", "pred_cnn"), ("routage", "pred_route"),
                 ("plafond théorique", "pred_oracle")]:
    print(f"{nom:18s} {macro(d, d[col]):16.3f} {macro(d, d[col], d['poids_doc']):15.3f}"
          f" {accuracy_score(y, d[col]):9.3f} {int((d[col] != y).sum()):8d}")

groupes = {k: v.index.values for k, v in d.groupby("doc_name")}
docs = np.array(list(groupes))
rng = np.random.default_rng(0)
dif = []
for _ in range(1000):
    idx = np.concatenate([groupes[k] for k in rng.choice(docs, size=len(docs), replace=True)])
    s = d.loc[idx]
    dif.append([macro(s, s["pred_route"]) - macro(s, s["pred_base"]),
                macro(s, s["pred_route"], s["poids_doc"]) - macro(s, s["pred_base"], s["poids_doc"])])
dif = np.array(dif)
print("\nBootstrap apparié par document (routage moins baseline), 1 000 tirages :")
for i, nom in enumerate(["macro-F1 par page", "macro-F1 par document"]):
    lo, hi = np.percentile(dif[:, i], [2.5, 97.5])
    print(f"  {nom} : moyenne = {dif[:, i].mean():+.3f} | IC 95 % = [{lo:+.3f} ; {hi:+.3f}]"
          f" | routage meilleur dans {(dif[:, i] > 0).mean() * 100:.0f} % des tirages")
d.to_csv("data/cv_oof_predictions_route.csv", index=False)
