"""Interface graphique du PFA : classification automatique de pages de documents scannés.

Lancer depuis le dossier du projet :   streamlit run app.py
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import pipeline as P

RACINE = Path(__file__).resolve().parent
MODELES = RACINE / "models"
EXTENSIONS = ["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp", "pdf"]

st.set_page_config(page_title="Classification de documents scannés", page_icon="📄", layout="wide")


# ----------------------------------------------------------------------------- utilitaires d'affichage
def afficher_image(img, legende=None):
    try:
        st.image(img, caption=legende, width="stretch")
    except Exception:                                   # anciennes versions de Streamlit
        st.image(img, caption=legende, use_container_width=True)


def afficher_tableau(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except Exception:
        st.dataframe(df, hide_index=True, use_container_width=True)


def image_en_png(img):
    tampon = io.BytesIO()
    img.save(tampon, format="PNG")
    return tampon.getvalue()


# ----------------------------------------------------------------------------- chargement (mis en cache)
@st.cache_resource(show_spinner="Chargement des modèles…")
def charger_modeles():
    try:
        return P.charger_artefacts(MODELES), None
    except FileNotFoundError:
        return None, "absent"
    except Exception as e:                              # fichier corrompu, versions incompatibles…
        return None, f"{type(e).__name__} : {e}"


@st.cache_data(show_spinner=False, max_entries=64)
def analyser_octets(png, ocr_fidele, _art):
    """OCR + probabilités des deux modèles. Le résultat ne dépend pas du seuil (appliqué ensuite)."""
    return P.analyser(P.ouvrir_image(io.BytesIO(png)), _art, ocr_fidele)


@st.cache_data(show_spinner=False, max_entries=8)
def rendre_pdf(octets, nb_max):
    n = P.nombre_pages_pdf(octets)
    indices = list(range(min(n, nb_max)))
    return n, [image_en_png(im) for im in P.rendre_pages_pdf(octets, indices)]


@st.cache_data(show_spinner=False)
def charger_exemples():
    chemin = RACINE / "data" / "meta_test.csv"
    if not chemin.exists():
        return None
    df = pd.read_csv(chemin)
    df = df[df["image"].map(lambda x: (RACINE / x).exists())].reset_index(drop=True)
    return df if len(df) else None


art, erreur_modeles = charger_modeles()

st.title("📄 Classification automatique de documents scannés")
st.caption("PFA IADB · EMSI · 2026–2027 — déposez une page de document, le système en reconnaît le type.")

if art is None:
    if erreur_modeles == "absent":
        st.error("Les modèles ne sont pas encore entraînés (dossier `models/` introuvable).")
        st.markdown("Dans le terminal, depuis le dossier du projet :")
        st.code("python train_final.py 0      # environ 10 minutes\nstreamlit run app.py", language="bash")
    else:
        st.error(f"Impossible de charger les modèles : {erreur_modeles}")
    st.stop()

classes = art["classes"]
seuil_valide = int(art["config"].get("route_threshold", P.SEUIL_DEFAUT))

# ----------------------------------------------------------------------------- barre latérale
with st.sidebar:
    st.header("Réglages")
    ocr_fidele = st.toggle(
        "OCR sur la page normalisée", value=True,
        help="Activé : la page est d'abord redimensionnée en carré de 1025 × 1025, comme les pages utilisées "
             "à l'entraînement (recommandé). Désactivé : l'OCR lit l'image d'origine.")
    seuil = st.slider(
        "Seuil de routage T (mots lus par l'OCR)", 0, 100, seuil_valide,
        help="Si l'OCR lit moins de T mots, la décision vient du CNN (image) ; sinon de la baseline (texte). "
             f"La valeur validée par la validation croisée est T = {seuil_valide}. La modifier sert à explorer.")
    afficher_texte = st.checkbox("Afficher le texte lu par l'OCR", value=True)
    nb_max_pages = st.slider("Pages maximum analysées par PDF", 1, 30, 5)
    st.divider()
    st.subheader("État des modèles")
    st.success("Baseline texte (TF-IDF) chargée")
    if art["cnn"] is not None:
        st.success(f"CNN image chargé (graine {art['seed_cnn']}, {art['appareil']})")
    else:
        st.warning(art["avertissement"] or "CNN indisponible")
    st.caption(f"Entraînés sur {art['config'].get('trained_on', 'train+val')} "
               f"({art['config'].get('n_pages', '?')} pages).")


# ----------------------------------------------------------------------------- affichage d'un résultat
def afficher_page(cle, nom, img, png, vrai=None, ouvert=True):
    res = analyser_octets(png, ocr_fidele, art)
    d = P.decider(res, classes, seuil)
    with st.expander(f"{nom} — {P.libelle(d['classe'])} ({d['confiance']:.0%})", expanded=ouvert):
        col_img, col_res = st.columns([1, 1.4])
        with col_img:
            afficher_image(img)
        with col_res:
            with st.container(border=True):
                st.markdown(f"### {P.libelle(d['classe'])}")
                st.caption(f"Catégorie technique : `{d['classe']}`")
                c1, c2, c3 = st.columns(3)
                c1.metric("Score du modèle", f"{d['confiance']:.0%}",
                          help="Probabilité attribuée par le modèle décisif. Indicatif : ce score n'est pas calibré.")
                c2.metric("Modèle décisif", "CNN (image)" if d["modele"] == "cnn" else "Baseline (texte)")
                c3.metric("Mots lus par l'OCR", res["n_ocr"])
                if d["confiance"] < P.SEUIL_CONFIANCE:
                    st.warning("Score faible : cette page mérite une vérification par une personne.")
                st.info(d["raison"])
                if vrai is not None:
                    if vrai == d["classe"]:
                        st.success(f"Correct : la vraie catégorie est « {P.libelle(vrai)} ».")
                    else:
                        st.error(f"Erreur : la vraie catégorie est « {P.libelle(vrai)} ».")
            st.markdown("**Scores par catégorie** (modèle décisif)")
            for classe, p in sorted(d["probas"].items(), key=lambda kv: -kv[1]):
                st.progress(min(max(p, 0.0), 1.0), text=f"{P.libelle(classe)} — {p:.0%}")
        with st.expander("Comparer les deux modèles"):
            lignes = [{"Modèle": "Baseline (texte)", "Prédiction": P.libelle(d["pred_base"]),
                       "Score": f"{d['conf_base']:.0%}"}]
            if d["pred_cnn"] is not None:
                lignes.append({"Modèle": "CNN (image)", "Prédiction": P.libelle(d["pred_cnn"]),
                               "Score": f"{d['conf_cnn']:.0%}"})
                if d["pred_cnn"] != d["pred_base"]:
                    st.caption("Les deux modèles ne sont pas d'accord sur cette page : le routage choisit celui "
                               "qui convient selon la quantité de texte lue.")
            afficher_tableau(pd.DataFrame(lignes))
            st.caption(f"Temps : OCR {res['secondes_ocr']:.1f} s · CNN {res['secondes_cnn']:.2f} s")
        if afficher_texte:
            with st.expander("Texte lu par l'OCR"):
                st.text_area("Texte", res["texte"] or "(aucun texte lu)", height=220,
                             disabled=True, key=f"txt_{cle}", label_visibility="collapsed")
    return d


def synthese(lignes):
    if len(lignes) < 2:
        return
    df = pd.DataFrame(lignes)
    afficher_tableau(df)
    plus_frequent = df["Type prédit"].mode().iloc[0]
    st.caption(f"Type le plus fréquent parmi les {len(df)} pages : **{plus_frequent}**.")


# ----------------------------------------------------------------------------- onglets
onglet_analyse, onglet_perf, onglet_methode = st.tabs(["🔍 Analyser", "📊 Performances", "📘 Méthode et limites"])

with onglet_analyse:
    source = st.radio("Source de la page", ["Importer un fichier", "Page d'exemple (jeu de test)"],
                      horizontal=True, label_visibility="collapsed")

    if source == "Importer un fichier":
        fichiers = st.file_uploader(
            "Déposez une ou plusieurs images (PNG, JPEG, TIFF…) ou un PDF", type=EXTENSIONS,
            accept_multiple_files=True)
        if not fichiers:
            st.info("En attente d'un document. Les PDF sont lus page par page (réglage dans la barre latérale).")
        resume = []
        for f in fichiers or []:
            try:                                       # un fichier illisible ne bloque pas les autres
                octets = f.getvalue()
                if f.name.lower().endswith(".pdf"):
                    n, pages = rendre_pdf(octets, nb_max_pages)
                    if n > len(pages):
                        st.caption(f"{f.name} : {n} pages, seules les {len(pages)} premières sont analysées.")
                    items = [(f"{f.name} · page {i + 1}/{n}", png) for i, png in enumerate(pages)]
                else:
                    items = [(f.name, octets)]
                for i, (nom, png) in enumerate(items):
                    img = P.ouvrir_image(io.BytesIO(png))
                    d = afficher_page(f"{f.name}_{i}", nom, img, png,
                                      ouvert=(len(fichiers) == 1 and len(items) <= 2))
                    resume.append({"Page": nom, "Type prédit": P.libelle(d["classe"]),
                                   "Score": f"{d['confiance']:.0%}",
                                   "Modèle décisif": "CNN" if d["modele"] == "cnn" else "Baseline"})
            except Exception as e:
                if type(e).__name__ == "TesseractNotFoundError":
                    st.error("Tesseract (OCR) n'est pas installé. Sur Mac : `brew install tesseract`.")
                    break
                st.error(f"{f.name} : impossible d'analyser ce fichier ({type(e).__name__}). "
                         "Vérifiez qu'il s'agit bien d'une image ou d'un PDF non protégé.")
        if resume and len(resume) > 1:
            st.subheader("Synthèse")
            synthese(resume)

    else:
        exemples = charger_exemples()
        st.warning("Ces pages viennent du jeu de test : les modèles ne les ont jamais vues à l'entraînement. "
                   "Elles servent à illustrer le fonctionnement, pas à régler le système.")
        if exemples is None:
            st.info("Le jeu de données n'est pas présent dans `data/` : utilisez plutôt l'import de fichiers.")
        else:
            c1, c2 = st.columns([2, 1])
            filtre = c1.selectbox("Catégorie", ["Toutes"] + [P.libelle(c) for c in classes])
            tirer = c2.button("🎲 Tirer une page au hasard", type="primary")
            if tirer or "exemple" not in st.session_state:
                pool = exemples if filtre == "Toutes" else exemples[
                    exemples["doc_category"].map(P.libelle) == filtre]
                st.session_state["exemple"] = pool.sample(1).iloc[0].to_dict()
            ex = st.session_state["exemple"]
            chemin = RACINE / ex["image"]
            png = chemin.read_bytes()
            img = P.ouvrir_image(io.BytesIO(png))
            afficher_page("exemple", f"Exemple : {chemin.name[:12]}…", img, png, vrai=ex["doc_category"])

with onglet_perf:
    st.subheader("Évaluation finale sur le jeu de test")
    chemin_res = RACINE / "data" / "resultats_test.json"
    if chemin_res.exists():
        r = json.loads(chemin_res.read_text())
        st.caption(f"{r['n_pages']} pages, {r['n_documents']} documents, évalué le {r['date'][:10]} · "
                   f"seuil T = {r['seuil_routage']} · graines du CNN : {r['graines']}")
        lignes = []
        for cle, nom in [("baseline", "Baseline texte"), ("cnn", "CNN image"), ("routage", "Routage (système final)")]:
            s = r["systemes"][cle]
            et = (lambda k: f" ± {s[k + '_ecart_type']:.3f}" if k + "_ecart_type" in s else "")
            lignes.append({"Système": nom, "Macro-F1 (page)": f"{s['macro_f1_page']:.3f}{et('macro_f1_page')}",
                           "Macro-F1 (document)": f"{s['macro_f1_doc']:.3f}{et('macro_f1_doc')}",
                           "Accuracy": f"{s['accuracy']:.3f}{et('accuracy')}", "Erreurs": f"{s['erreurs']:.0f}"})
        afficher_tableau(pd.DataFrame(lignes))
        st.caption("Pour le CNN et le routage : moyenne ± écart-type sur les graines.")
    else:
        st.info("L'évaluation finale n'a pas encore été exécutée. Elle se lance une seule fois, dans le terminal : "
                "`python evaluation_finale.py`. Les résultats apparaîtront ici.")
    st.subheader("Résultats de développement (validation croisée sur train + val)")
    st.caption("5 plis groupés par document, 7 558 pages, 1 692 documents. Ces chiffres ont servi à choisir "
               "la règle de routage : ils ne remplacent pas l'évaluation sur le test.")
    afficher_tableau(pd.DataFrame([
        {"Système": "Baseline texte", "Macro-F1 (page)": "0,911", "Macro-F1 (document)": "0,922",
         "Accuracy": "0,928", "Erreurs": "544"},
        {"Système": "CNN image", "Macro-F1 (page)": "0,861", "Macro-F1 (document)": "0,913",
         "Accuracy": "0,875", "Erreurs": "942"},
        {"Système": "Routage (T = 10)", "Macro-F1 (page)": "0,927", "Macro-F1 (document)": "0,935",
         "Accuracy": "0,944", "Erreurs": "424"},
    ]))

with onglet_methode:
    st.subheader("Ce que fait le système, en quatre étapes")
    st.markdown("""
1. **Lecture (OCR)** : Tesseract transforme l'image de la page en texte, comme un lecteur automatique.
2. **Baseline texte** : le texte devient une « fiche de mots-clés pondérés » (TF-IDF), puis une régression
   logistique estime la probabilité de chaque catégorie.
3. **CNN image** : un réseau ResNet-18 regarde l'aspect de la page (colonnes, schémas, photos, tableaux), sans lire.
4. **Routage** : si l'OCR lit moins de **T = 10 mots**, la page contient trop peu de texte et on suit le CNN ;
   sinon on suit la baseline. Sur la validation croisée, cette règle évite environ 22 % des erreurs de la baseline.
""")
    st.subheader("Les six catégories reconnues")
    afficher_tableau(pd.DataFrame([{"Catégorie technique": c, "Libellé": P.libelle(c)} for c in classes]))
    st.subheader("Limites à connaître")
    st.markdown("""
- Les modèles sont entraînés sur **DocLayNet-base** (environ 7 500 pages, 6 catégories, surtout en anglais) :
  ils ne reconnaissent que ces six types de documents et fonctionnent moins bien sur d'autres langues
  (russe, chinois, japonais) ou sur des documents très différents (cartes d'identité, chèques, etc.).
- Chaque source du jeu appartient à une seule catégorie : le modèle peut en partie reconnaître **le style d'une source**
  plutôt que le type de document. Les résultats mesurent la généralisation à de nouveaux documents de sources connues.
- Le **score** affiché est la probabilité du modèle, pas une garantie : il n'est pas calibré.
- Le CNN est moins bon que la baseline sur les manuels techniques et les règlements de l'aviation
  (environ 39 % et 23 % d'erreurs en validation croisée).
- Aucune donnée personnelle réelle n'est utilisée pour l'entraînement ; ne déposez pas de documents confidentiels
  sur une version hébergée en ligne de cette application.
""")
