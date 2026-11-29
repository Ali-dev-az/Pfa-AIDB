import numpy as np
import pandas as pd

d = pd.read_csv("data/cv_oof_predictions_route.csv")
y = d["doc_category"]
d["err_base"] = d["pred_base"] != y
d["err_cnn"] = d["pred_cnn"] != y
d["err_route"] = d["pred_route"] != y

bas = d["n_ocr"] < 10
print("Pages routées vers le CNN (moins de 10 mots lus par l'OCR) :", int(bas.sum()),
      "sur", len(d), f"({100 * bas.mean():.1f} %)")
print("  sur ces pages : erreurs baseline =", int(d.loc[bas, "err_base"].sum()),
      "| CNN =", int(d.loc[bas, "err_cnn"].sum()))
print("  sur les autres pages : erreurs baseline =", int(d.loc[~bas, "err_base"].sum()),
      "| routage =", int(d.loc[~bas, "err_route"].sum()), "\n")

print("Collections des pages routées :")
g = d[bas].groupby("collection").agg(pages=("err_base", "size"), baseline=("err_base", "sum"),
                                     cnn=("err_cnn", "sum"))
print(g.sort_values("pages", ascending=False).head(10).to_string(), "\n")

print("Erreurs par collection, baseline contre routage (les 12 collections avec le plus d'erreurs restantes) :")
r = d.groupby("collection").agg(pages=("err_base", "size"), baseline=("err_base", "sum"),
                                routage=("err_route", "sum"))
r["gain"] = r["baseline"] - r["routage"]
print(r.sort_values("routage", ascending=False).head(12).to_string(), "\n")

print("Sensibilité au seuil (description uniquement ; le seuil du protocole reste 10) :")
print(f"{'seuil':>6s} {'pages routées':>14s} {'erreurs':>8s}")
for T in [0, 1, 2, 3, 5, 10, 15, 20, 30, 50, 100]:
    p = np.where(d["n_ocr"] < T, d["pred_cnn"], d["pred_base"])
    print(f"{T:6d} {int((d['n_ocr'] < T).sum()):14d} {int((p != y).sum()):8d}")
