"""Évaluation finale sur le jeu de TEST. À EXÉCUTER UNE SEULE FOIS.

Les modèles (models/) ont été entraînés sur train + val par train_final.py : le test ne les a
jamais vus. Les systèmes évalués sont ceux fixés avant d'ouvrir le test :
  - baseline TF-IDF + régression logistique ;
  - CNN ResNet-18 (une ligne par graine, puis moyenne et écart-type) ;
  - routage : CNN si l'OCR lit moins de T mots (T = 10, valeur de la validation croisée), sinon baseline.
Aucun réglage n'est permis après lecture de ces résultats.

Usage :  python evaluation_finale.py
"""
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

import pipeline as P

VERROU = Path("data/.evaluation_test_faite")
SORTIE_JSON = Path("data/resultats_test.json")
SORTIE_CSV = Path("data/predictions_test.csv")
TIRAGES = 2000

if VERROU.exists() and "--force" not in sys.argv:
    print("L'évaluation finale a déjà été exécutée (", VERROU, ").")
    print("Le protocole prévoit une seule évaluation sur le test. Résultats : ", SORTIE_JSON)
    sys.exit(1)

print(__doc__)
if "--oui" not in sys.argv:
    if input("Tapez OUI pour lancer l'évaluation finale sur le jeu de test : ").strip() != "OUI":
        print("Annulé.")
        sys.exit(0)

art = P.charger_artefacts("models")
classes, seuil = art["classes"], art["config"].get("route_threshold", P.SEUIL_DEFAUT)
graines = [g for g in art["config"].get("cnn_seeds", []) if Path(f"models/cnn_seed{g}.pt").exists()]
if not graines:
    print("Aucun CNN trouvé dans models/ : lancez d'abord python train_final.py 0 1 2")
    sys.exit(1)

# ------------------------------------------------------------------ données de test
X = np.load("data/images_224_test.npy")
meta = pd.read_csv("data/meta_test.csv")
assert len(X) == len(meta), "images et métadonnées de test désalignées"
meta = meta.merge(pd.read_csv("data/collections.csv")[["image", "collection"]], on="image", how="left")
textes = [(Path("data/ocr_texts/test") / (Path(p).stem + ".txt")).read_text(errors="ignore") for p in meta["image"]]
n_ocr = np.array([P.compter_mots(t) for t in textes])
y = meta["doc_category"].values
docs = meta["doc_name"].values
poids_doc = 1.0 / meta.groupby("doc_name")["image"].transform("size").values
print(f"\nTest : {len(meta)} pages, {meta['doc_name'].nunique()} documents, seuil de routage T = {seuil}")

# ------------------------------------------------------------------ prédictions
p_base = art["clf"].predict_proba(art["vectorizer"].transform(textes))
pred_base = np.array(classes)[p_base.argmax(1)]
import torch  # noqa: E402

appareil = P.choisir_appareil()
pred_cnn, pred_route = {}, {}
for g in graines:
    model = P.construire_resnet(len(classes))
    model.load_state_dict(torch.load(f"models/cnn_seed{g}.pt", map_location="cpu"))
    model.to(appareil)
    pc = np.array(classes)[P.probas_cnn(model, X, appareil).argmax(1)]
    pred_cnn[g] = pc
    pred_route[g] = np.where(n_ocr < seuil, pc, pred_base)


def macro(yt, yp, w=None):
    return f1_score(yt, yp, average="macro", labels=np.unique(yt), zero_division=0, sample_weight=w)


def scores(yp):
    return {"macro_f1_page": macro(y, yp), "macro_f1_doc": macro(y, yp, poids_doc),
            "accuracy": accuracy_score(y, yp), "erreurs": int((yp != y).sum())}


systemes = {"baseline": scores(pred_base)}
par_graine = {"cnn": {g: scores(pred_cnn[g]) for g in graines},
              "routage": {g: scores(pred_route[g]) for g in graines}}
for nom in ["cnn", "routage"]:
    lignes = list(par_graine[nom].values())
    systemes[nom] = {k: float(np.mean([l[k] for l in lignes])) for k in lignes[0]}
    systemes[nom].update({k + "_ecart_type": float(np.std([l[k] for l in lignes])) for k in lignes[0]})

# ------------------------------------------------------------------ bootstrap apparié par document
groupes = {d: np.where(docs == d)[0] for d in np.unique(docs)}
liste_docs = np.array(list(groupes))
rng = np.random.default_rng(0)
difs = {(nom, g): [] for nom in ["routage", "cnn"] for g in graines}
for _ in range(TIRAGES):
    idx = np.concatenate([groupes[d] for d in rng.choice(liste_docs, size=len(liste_docs), replace=True)])
    yt, pb, w = y[idx], pred_base[idx], poids_doc[idx]
    base_page, base_doc = macro(yt, pb), macro(yt, pb, w)
    for g in graines:
        for nom, pred in [("routage", pred_route[g]), ("cnn", pred_cnn[g])]:
            difs[(nom, g)].append([macro(yt, pred[idx]) - base_page, macro(yt, pred[idx], w) - base_doc])
bootstrap = {}
for (nom, g), v in difs.items():
    v = np.array(v)
    bootstrap[f"{nom}_moins_baseline_graine{g}"] = {
        mode: {"moyenne": float(v[:, j].mean()), "ic95": [float(x) for x in np.percentile(v[:, j], [2.5, 97.5])]}
        for j, mode in enumerate(["page", "document"])}

# ------------------------------------------------------------------ détails (routage, première graine)
g0 = graines[0]
rapport = classification_report(y, pred_route[g0], labels=classes, output_dict=True, zero_division=0)
cm = confusion_matrix(y, pred_route[g0], labels=classes)
meta["pred_baseline"] = pred_base
for g in graines:
    meta[f"pred_cnn_seed{g}"] = pred_cnn[g]
    meta[f"pred_routage_seed{g}"] = pred_route[g]
meta["n_ocr"] = n_ocr
meta.to_csv(SORTIE_CSV, index=False)

meta["err_base"] = pred_base != y
meta["err_route"] = pred_route[g0] != y
par_coll = meta.groupby("collection").agg(pages=("err_base", "size"), erreurs_baseline=("err_base", "sum"),
                                          erreurs_routage=("err_route", "sum")).sort_values("pages", ascending=False)

resultats = {
    "date": datetime.datetime.now().isoformat(timespec="seconds"), "n_pages": int(len(meta)),
    "n_documents": int(meta["doc_name"].nunique()), "seuil_routage": int(seuil), "graines": graines,
    "classes": classes, "systemes": systemes, "par_graine": {k: {str(g): v for g, v in d.items()}
                                                             for k, d in par_graine.items()},
    "pages_routees": int((n_ocr < seuil).sum()), "bootstrap_apparie": bootstrap,
    "par_classe_routage_graine": {"graine": g0, "rapport": rapport, "matrice_confusion": cm.tolist()},
}
SORTIE_JSON.write_text(json.dumps(resultats, indent=2, ensure_ascii=False))
VERROU.write_text(resultats["date"])

# ------------------------------------------------------------------ affichage
def ligne(nom, s):
    et = lambda k: f" ± {s[k + '_ecart_type']:.3f}" if k + "_ecart_type" in s else ""
    return (f"| {nom} | {s['macro_f1_page']:.3f}{et('macro_f1_page')} | {s['macro_f1_doc']:.3f}{et('macro_f1_doc')}"
            f" | {s['accuracy']:.3f}{et('accuracy')} | {s['erreurs']:.0f} |")


print("\n=== RÉSULTATS SUR LE JEU DE TEST (à recopier dans le README) ===\n")
print(f"Pages : {len(meta)} | documents : {meta['doc_name'].nunique()} | graines du CNN : {graines}"
      f" | seuil T = {seuil} | pages routées vers le CNN : {int((n_ocr < seuil).sum())}\n")
print("| Système | Macro-F1 (page) | Macro-F1 (document) | Accuracy | Erreurs |")
print("|---|---|---|---|---|")
for nom, libelle in [("baseline", "Baseline TF-IDF"), ("cnn", "CNN (moyenne des graines)"),
                     ("routage", "Routage (moyenne des graines)")]:
    print(ligne(libelle, systemes[nom]))
print("\nPar graine :")
for nom in ["cnn", "routage"]:
    for g, s in par_graine[nom].items():
        print(f"  {nom:8s} graine {g} : macro-F1 page = {s['macro_f1_page']:.3f} | document = {s['macro_f1_doc']:.3f}"
              f" | accuracy = {s['accuracy']:.3f} | erreurs = {s['erreurs']}")
print("\nBootstrap apparié par document (différence de macro-F1 avec la baseline, IC 95 %) :")
for cle, v in bootstrap.items():
    print(f"  {cle:36s} page : {v['page']['moyenne']:+.3f} [{v['page']['ic95'][0]:+.3f} ; {v['page']['ic95'][1]:+.3f}]"
          f" | document : {v['document']['moyenne']:+.3f} [{v['document']['ic95'][0]:+.3f} ; {v['document']['ic95'][1]:+.3f}]")
print(f"\nPar classe (routage, graine {g0}) :")
print(classification_report(y, pred_route[g0], labels=classes, digits=2, zero_division=0))
print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
print(pd.DataFrame(cm, index=classes, columns=classes).to_string())
print("\nErreurs par collection (test) :")
print(par_coll.head(12).to_string())
print(f"\nRésultats enregistrés : {SORTIE_JSON} et {SORTIE_CSV}")
print("Ne relancez pas cette évaluation pour « améliorer » les chiffres : le test ne doit servir qu'une fois.")
