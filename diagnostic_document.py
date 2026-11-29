import subprocess
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score

idx = pd.read_csv("data/doclaynet_index.csv")[["image", "doc_name", "page_no", "n_mots"]]
col = pd.read_csv("data/collections.csv")[["image", "collection"]]
b = pd.read_csv("data/baseline_val_predictions.csv")[["image", "doc_category", "prediction"]]
d = b.rename(columns={"prediction": "base"}).merge(idx, on="image").merge(col, on="image")
for s in [0, 1, 2]:
    c = pd.read_csv(f"data/cnn_val_predictions_seed{s}.csv")[["image", "prediction"]]
    d = d.merge(c.rename(columns={"prediction": f"cnn{s}"}), on="image")
d["err_base"] = d.doc_category != d.base
for s in [0, 1, 2]:
    d[f"err_cnn{s}"] = d.doc_category != d[f"cnn{s}"]

g = d.groupby("doc_name").agg(collection=("collection", "first"), categorie=("doc_category", "first"),
                              pages=("base", "size"), err_base=("err_base", "sum"),
                              err_cnn0=("err_cnn0", "sum"), err_cnn1=("err_cnn1", "sum"),
                              err_cnn2=("err_cnn2", "sum"))
print("Documents de val avec le plus d'erreurs du CNN (graine 0) :")
print(g.sort_values("err_cnn0", ascending=False).head(8).to_string())
print("\nDocuments distincts dans la collection 'manuals' (val) :",
      d[d.collection == "manuals"].doc_name.nunique())

top = g.sort_values("err_cnn0", ascending=False).index[0]
rest = d[d.doc_name != top]
labels_all, labels_rest = sorted(d.doc_category.unique()), sorted(rest.doc_category.unique())
print(f"\nDocument écarté : {top} ({int((d.doc_name == top).sum())} pages)")
print(f"{'':14s} {'tous les documents':>26s} | {'sans ce document':>26s}")
for nom, c in [("baseline", "base"), ("CNN graine 0", "cnn0"), ("CNN graine 1", "cnn1"), ("CNN graine 2", "cnn2")]:
    f_all = f1_score(d.doc_category, d[c], average="macro", labels=labels_all, zero_division=0)
    f_rest = f1_score(rest.doc_category, rest[c], average="macro", labels=labels_rest, zero_division=0)
    print(f"{nom:14s} macro-F1 = {f_all:.3f} acc = {accuracy_score(d.doc_category, d[c]):.3f}"
          f" | macro-F1 = {f_rest:.3f} acc = {accuracy_score(rest.doc_category, rest[c]):.3f}")

x = d[(d.doc_name == top) & (d.cnn0 == "government_tenders")].sort_values("page_no")
print(f"\nPages de ce document prises pour des appels d'offres (CNN, graine 0) : {len(x)}")
print("Numéros de pages :", x.page_no.tolist()[:25])
print("Médiane de mots de référence de ces pages :", x.n_mots.median())
for p in x.image.head(3):
    subprocess.run(["open", p])
