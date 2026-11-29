import glob
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("data/cv_fold*.csv"))], ignore_index=True)
d = d.merge(pd.read_csv("data/collections.csv")[["image", "collection"]], on="image")
d["poids_doc"] = 1.0 / d.groupby("doc_name")["image"].transform("size")
print("Pages :", len(d), "| documents :", d["doc_name"].nunique(), "| plis :", d["fold"].nunique(), "\n")

def scores(df, col):
    y, p = df["doc_category"].values, df[col].values
    lab = np.unique(y)
    return (f1_score(y, p, average="macro", labels=lab, zero_division=0),
            f1_score(y, p, average="macro", labels=lab, zero_division=0, sample_weight=df["poids_doc"].values),
            accuracy_score(y, p))

print("Macro-F1 par pli (par page) :")
for k, g in d.groupby("fold"):
    print(f"  pli {k} : baseline = {scores(g, 'pred_base')[0]:.3f} | CNN = {scores(g, 'pred_cnn')[0]:.3f}"
          f" | documents = {g['doc_name'].nunique()}")

print("\nScores sur toutes les prédictions hors pli :")
print(f"{'':10s} {'macro-F1 (page)':>16s} {'macro-F1 (doc)':>15s} {'accuracy':>9s}")
for nom, col in [("baseline", "pred_base"), ("CNN", "pred_cnn")]:
    a, b, c = scores(d, col)
    print(f"{nom:10s} {a:16.3f} {b:15.3f} {c:9.3f}")

groupes = {k: v.index.values for k, v in d.groupby("doc_name")}
docs = np.array(list(groupes))
rng = np.random.default_rng(0)
dif = []
for _ in range(1000):
    idx = np.concatenate([groupes[k] for k in rng.choice(docs, size=len(docs), replace=True)])
    s = d.loc[idx]
    sb, sc = scores(s, "pred_base"), scores(s, "pred_cnn")
    dif.append([sc[0] - sb[0], sc[1] - sb[1]])
dif = np.array(dif)
print("\nBootstrap apparié par document (CNN moins baseline), 1 000 tirages :")
for i, nom in enumerate(["macro-F1 par page", "macro-F1 par document"]):
    lo, hi = np.percentile(dif[:, i], [2.5, 97.5])
    print(f"  {nom} : moyenne = {dif[:, i].mean():+.3f} | IC 95 % = [{lo:+.3f} ; {hi:+.3f}]"
          f" | CNN meilleur dans {(dif[:, i] > 0).mean() * 100:.0f} % des tirages")

d["err_base"] = d["doc_category"] != d["pred_base"]
d["err_cnn"] = d["doc_category"] != d["pred_cnn"]
g = d.groupby("collection").agg(pages=("err_cnn", "size"), documents=("doc_name", "nunique"),
                                err_baseline=("err_base", "sum"), err_cnn=("err_cnn", "sum"))
g["taux_base_%"] = (100 * g["err_baseline"] / g["pages"]).round(1)
g["taux_cnn_%"] = (100 * g["err_cnn"] / g["pages"]).round(1)
print("\nErreurs par collection (au moins 30 pages) :")
print(g[g["pages"] >= 30].sort_values("taux_cnn_%", ascending=False).to_string())

d.to_csv("data/cv_oof_predictions.csv", index=False)
