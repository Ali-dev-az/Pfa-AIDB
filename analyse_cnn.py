import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix

col = pd.read_csv("data/collections.csv")[["image", "doc_name", "collection"]]
b = pd.read_csv("data/baseline_val_predictions.csv")[["image", "doc_category", "prediction"]]
b = b.rename(columns={"prediction": "pred_base"})
c = pd.read_csv("data/cnn_val_predictions_seed0.csv")[["image", "prediction"]]
c = c.rename(columns={"prediction": "pred_cnn"})
d = b.merge(c, on="image").merge(col, on="image")
d["err_base"] = d["doc_category"] != d["pred_base"]
d["err_cnn"] = d["doc_category"] != d["pred_cnn"]

labels = sorted(d["doc_category"].unique())
cm = pd.DataFrame(confusion_matrix(d["doc_category"], d["pred_cnn"], labels=labels),
                  index=labels, columns=labels)
print("Matrice de confusion du CNN (lignes = vrai, colonnes = prédit) :")
print(cm.to_string(), "\n")

fp = d[(d["pred_cnn"] == "government_tenders") & (d["doc_category"] != "government_tenders")]
print("Pages prises à tort pour des appels d'offres, par vraie catégorie et collection :")
print(fp.groupby(["doc_category", "collection"]).size().to_string(), "\n")

print("Erreurs par collection (val, au moins 10 pages) :")
g = d.groupby("collection").agg(pages=("err_cnn", "size"), cnn=("err_cnn", "sum"), baseline=("err_base", "sum"))
print(g[g.pages >= 10].sort_values("cnn", ascending=False).to_string(), "\n")

print("Complémentarité sur", len(d), "pages :")
print("  les deux ont raison      :", int((~d.err_base & ~d.err_cnn).sum()))
print("  les deux se trompent     :", int((d.err_base & d.err_cnn).sum()))
print("  CNN seul a raison        :", int((d.err_base & ~d.err_cnn).sum()))
print("  baseline seule a raison  :", int((~d.err_base & d.err_cnn).sum()), "\n")

y = d["doc_category"].values
pb, pc = d["pred_base"].values, d["pred_cnn"].values
groupes = {k: v.index.values for k, v in d.groupby("doc_name")}
docs = np.array(list(groupes))
rng = np.random.default_rng(0)
diffs = []
for _ in range(2000):
    idx = np.concatenate([groupes[k] for k in rng.choice(docs, size=len(docs), replace=True)])
    lab = np.unique(y[idx])
    diffs.append(f1_score(y[idx], pc[idx], average="macro", labels=lab, zero_division=0)
                 - f1_score(y[idx], pb[idx], average="macro", labels=lab, zero_division=0))
diffs = np.array(diffs)
lo, hi = np.percentile(diffs, [2.5, 97.5])
print("Bootstrap apparié par document (macro-F1 CNN moins baseline) :")
print(f"  différence moyenne = {diffs.mean():+.3f} | IC 95 % = [{lo:+.3f} ; {hi:+.3f}]")
print(f"  part des tirages où le CNN fait mieux : {(diffs > 0).mean() * 100:.1f} %")
