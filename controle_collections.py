import json, pathlib
import pandas as pd

idx = pd.read_csv("data/doclaynet_index.csv")

def collection(img):
    ann = pathlib.Path(img.replace("/images/", "/annotations/")).with_suffix(".json")
    return json.loads(ann.read_text())["metadata"].get("collection")

idx["collection"] = idx["image"].apply(collection)
idx[["image", "split", "doc_category", "doc_name", "collection"]].to_csv(
    "data/collections.csv", index=False)

print("Collections distinctes :", idx["collection"].nunique(),
      "| valeurs manquantes :", int(idx["collection"].isna().sum()))

print("\nCollections distinctes par catégorie :")
print(idx.groupby("doc_category")["collection"].nunique().to_string())

pur = idx.groupby("collection")["doc_category"].nunique()
print("\nCollections liées à plusieurs catégories :", int((pur > 1).sum()), "sur", len(pur))

sets = {s: set(idx[idx.split == s]["collection"].dropna()) for s in ["train", "val", "test"]}
print("\nCollections par lot :", {s: len(v) for s, v in sets.items()})
print("Communes train/val  :", len(sets["train"] & sets["val"]))
print("Communes train/test :", len(sets["train"] & sets["test"]))
print("Présentes en val mais absentes du train :", sorted(sets["val"] - sets["train"]))
print("Présentes en test mais absentes du train :", sorted(sets["test"] - sets["train"]))

p = pd.read_csv("data/baseline_val_predictions.csv").merge(
    idx[["image", "collection"]], on="image")
p["erreur"] = p["doc_category"] != p["prediction"]
p["collection_vue_en_train"] = p["collection"].isin(sets["train"])
res = p.groupby("collection_vue_en_train").agg(pages=("erreur", "size"), erreurs=("erreur", "sum"))
res["taux_erreur_%"] = (100 * res["erreurs"] / res["pages"]).round(1)
print("\nErreurs de la baseline selon que la collection a été vue ou non à l'entraînement :")
print(res)

print("\nTaux d'erreur par collection (val, collections avec au moins 10 pages) :")
c = p.groupby("collection").agg(pages=("erreur", "size"), erreurs=("erreur", "sum"))
c["taux_erreur_%"] = (100 * c["erreurs"] / c["pages"]).round(1)
print(c[c["pages"] >= 10].sort_values("taux_erreur_%", ascending=False).to_string())
