# Classification automatique de documents professionnels scannés

**PFA IADB 5e année · EMSI · Année universitaire 2026–2027**

Projet de comparaison entre une baseline **OCR + ML classique** (Tesseract, TF-IDF, régression logistique) et des modèles **image** (CNN) et **multimodaux** (texte + mise en page + image) pour classer le type d'un document scanné, avec une analyse détaillée des erreurs.

> Statut : projet en cours. Baseline, CNN et routage entre les deux évalués en validation croisée ; modèle multimodal et évaluation finale sur le jeu de test à venir. Dernière mise à jour : 29 novembre 2026.

---

## 1. Problématique

Les organisations qui traitent des dossiers (leasing, crédit, administration) reçoivent de nombreux documents scannés dont il faut d'abord identifier le type avant de les orienter. Ce projet étudie dans quelle mesure cette étape peut être automatisée, et si un modèle qui exploite la mise en page et l'image apporte un gain mesurable par rapport à une approche textuelle simple.

## 2. État d'avancement

| Étape | État |
|---|---|
| Choix du sujet et cahier des charges | fait |
| Téléchargement du jeu de données DocLayNet-base | fait |
| Indexation des 8 057 pages et vérification de l'absence de fuite entre splits | fait |
| Analyse exploratoire : quantité de texte par catégorie | fait |
| Test de l'OCR (Tesseract) sur des échantillons | fait |
| OCR de toutes les pages (`ocr_tous.py`) | fait |
| Baseline TF-IDF + régression logistique (évaluée sur val) | fait |
| Validation croisée groupée par document et intervalle de confiance de la baseline | fait |
| Analyse des erreurs de la baseline | fait |
| Contrôle des sources (collections) du jeu de données | fait |
| Modèle image : CNN ResNet-18 (3 graines, évalué sur val) | fait |
| Diagnostic du poids d'un document dans la validation officielle | fait |
| Comparaison baseline / CNN en validation croisée sur train + val, avec test apparié | fait |
| Routage entre baseline et CNN selon le texte lu par l'OCR, analyse de sensibilité | fait |
| Modèle multimodal ou fusion des probabilités des deux modèles | à faire |
| Évaluation finale sur le jeu de test (une seule fois) | à faire |
| Démonstrateur (Streamlit ou Gradio) | à faire |

## 3. Données

**Jeu utilisé : [DocLayNet](https://github.com/DS4SD/DocLayNet) (IBM Research), version réduite « base »** (`pierreguillou/DocLayNet-base` sur Hugging Face, environ 10 % du jeu complet).

- Licence indiquée par les auteurs : CDLA-Permissive-1.0.
- 6 catégories de documents (`doc_category`) : `financial_reports`, `government_tenders`, `laws_and_regulations`, `manuals`, `patents`, `scientific_articles`.
- Pour chaque page : une image PNG, un PDF d'une page et un fichier JSON d'annotations (métadonnées, texte de référence avec positions).

| Catégorie | Train | Val | Test |
|---|---|---|---|
| financial_reports | 2 284 | 171 | 172 |
| manuals | 1 422 | 180 | 77 |
| scientific_articles | 1 195 | 98 | 103 |
| laws_and_regulations | 1 084 | 117 | 86 |
| patents | 561 | 54 | 32 |
| government_tenders | 364 | 28 | 29 |
| **Total (pages)** | **6 910** | **648** | **499** |
| Documents d'origine distincts | 1 590 | 102 | 116 |

**Les données ne sont pas versionnées dans ce dépôt** (plusieurs Go). Voir la section « Reproduire » pour les récupérer.

### Sources (collections) du jeu

Les métadonnées contiennent un champ `collection` qui désigne la source d'un document. Le contrôle (`controle_collections.py`) donne :

- 26 collections au total ; **chaque collection appartient à une seule catégorie** (0 collection sur 26 liée à plusieurs catégories) ;
- toutes les collections de val (25) et de test (23) existent aussi dans le train : **aucune source nouvelle n'apparaît en val ni en test** ;
- nombre de collections par catégorie : `laws_and_regulations` 9, `patents` 7, `financial_reports` 3, `scientific_articles` 3, `manuals` 2, `government_tenders` 2.

Conséquence : les scores de ce projet mesurent la généralisation à de **nouveaux documents issus de sources déjà connues**, pas à de nouvelles sources. La source déterminant entièrement la catégorie, un modèle peut en partie reconnaître le style d'une source plutôt que le type de document, et ce jeu ne permet pas de séparer les deux.

### Limites connues du jeu

- Environ 95 % des documents sont en anglais (le reste en allemand, français et japonais, selon les auteurs). Quelques pages sont en chinois ou en russe.
- Les images sont redimensionnées en carré de 1025 × 1025 pixels : les proportions d'origine sont perdues (les dimensions d'origine sont conservées dans les métadonnées).
- Les 6 catégories sont grossières par rapport à d'autres jeux de classification de documents.
- Plusieurs pages proviennent du même document : elles ne sont pas indépendantes. La taille d'échantillon réelle du test est d'environ 116 documents, pas 499.
- Dans la validation officielle, la catégorie `manuals` est dominée par **un seul document** (un manuel Perl de 157 pages sur les 180 de la catégorie, soit 24 % de toutes les pages de val).
- Très petit effectif de test pour `government_tenders` (29 pages) et `patents` (32 pages).
- Aucun document marocain réel : ils relèvent de données personnelles et ne sont pas utilisés.

## 4. Structure du dépôt

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── explore_dataset.py        # indexe les pages, contrôle la fuite entre splits
├── compte_mots.py            # ajoute le nombre de mots de référence par page
├── test_ocr.py               # test d'OCR sur une page par catégorie (val)
├── ocr_echantillon.py        # OCR sur 30 pages par catégorie (train)
├── ocr_tous.py               # OCR parallèle de toutes les pages
├── baseline_tfidf.py         # baseline TF-IDF + régression logistique (train -> val)
├── baseline_cv.py            # validation croisée de la baseline + IC bootstrap par document
├── analyse_erreurs.py        # erreurs de la baseline par document, pages prises pour des brevets
├── voir_erreurs.py           # ouvre des pages mal classées et affiche leur texte OCR
├── ocr_vs_erreurs.py         # lien entre qualité de l'OCR et taux d'erreur
├── controle_collections.py   # sources (collections) : répartition entre catégories et lots
├── prepare_images.py         # images réduites 224 x 224 en niveaux de gris (fichiers .npy)
├── train_cnn.py              # fine-tuning du ResNet-18 : python train_cnn.py <graine> <époques>
├── analyse_cnn.py            # CNN : confusion, erreurs par collection, complémentarité, test apparié (val)
├── diagnostic_document.py    # poids d'un document sur les scores de la validation officielle
├── cv_compare.py             # validation croisée 5 plis (train + val) : baseline et CNN, mêmes plis
├── cv_analyse.py             # scores hors pli, test apparié par document, erreurs par collection
├── routage.py                # routage baseline / CNN selon le texte lu par l'OCR
├── routage_analyse.py        # pages routées, sensibilité au seuil, erreurs restantes
└── data/                     # non versionné, sauf les deux CSV de résultats
    ├── base_dataset/         # images, annotations et pdfs, par split
    ├── doclaynet_index.csv
    ├── ocr_echantillon.csv
    ├── ocr_texts/            # un fichier .txt par page, par split
    ├── collections.csv       # collection de chaque page
    ├── images_224_*.npy, meta_*.csv        # images réduites et métadonnées (pour le CNN)
    ├── baseline_val_predictions.csv, baseline_val_ocr_quality.csv
    ├── cnn_val_predictions_seed*.csv, cnn_resnet18_seed*.pt
    └── cv_fold*.csv, cv_oof_predictions*.csv   # prédictions hors pli
```

## 5. Reproduire

Testé sur macOS (puce Apple, accélération MPS de PyTorch), Python 3.13.

### 5.1 Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install tesseract
tesseract --version
```

### 5.2 Récupérer les données

Les versions récentes de la bibliothèque `datasets` (4.x) ne gèrent plus les jeux de données à script, ce qui est le cas de `DocLayNet-base`. On utilise donc `datasets<4` (voir `requirements.txt`).

```bash
python -c "
from datasets import load_dataset
load_dataset('pierreguillou/DocLayNet-base', trust_remote_code=True)
"
```

Cette commande télécharge l'archive (environ 3,8 Go) puis **échoue lors de la conversion** avec l'erreur `Float value ... was truncated converting to int64`. C'est attendu : le script du jeu déclare des coordonnées entières alors que certaines sont décimales. L'archive reste dans le cache Hugging Face, et nous la lisons directement sans passer par ce chargeur :

```bash
ZIP=$(find ~/.cache/huggingface -name "dataset_base.zip" | head -1)
mkdir -p data
unzip -q "$ZIP" -d data/
```

Il faut environ 4,5 Go d'espace libre. On obtient `data/base_dataset/{train,val,test}/{images,annotations,pdfs}` avec respectivement 6 910, 648 et 499 fichiers par dossier.

### 5.3 Enchaînement des scripts

```bash
python explore_dataset.py          # crée data/doclaynet_index.csv, vérifie la fuite entre splits
python compte_mots.py              # ajoute la colonne n_mots (texte de référence)
python test_ocr.py                 # 1 page par catégorie, sur val (optionnel)
python ocr_echantillon.py          # 30 pages par catégorie, sur train (optionnel)
caffeinate -i python ocr_tous.py   # OCR de toutes les pages, 4 processus en parallèle
python baseline_tfidf.py           # baseline ; écrit data/baseline_val_predictions.csv
python baseline_cv.py              # validation croisée de la baseline + intervalle de confiance
python analyse_erreurs.py          # analyse des erreurs par document
python ocr_vs_erreurs.py           # erreurs selon la qualité de l'OCR (écrit baseline_val_ocr_quality.csv)
python controle_collections.py     # écrit data/collections.csv
python prepare_images.py           # images 224 x 224 (quelques minutes)
for s in 0 1 2; do caffeinate -i python train_cnn.py $s 8; done   # environ 9 minutes par graine
python analyse_cnn.py              # analyse du CNN et test apparié sur val
python diagnostic_document.py      # poids d'un document sur la validation officielle
caffeinate -i python cv_compare.py # validation croisée 5 plis, environ 40 minutes
python cv_analyse.py               # scores hors pli et test apparié
python routage.py                  # routage (écrit data/cv_oof_predictions_route.csv)
python routage_analyse.py          # analyse du routage
```

`ocr_tous.py` écrit un fichier texte par page dans `data/ocr_texts/<split>/` et reprend là où il s'est arrêté s'il est interrompu. Contrôle de fin de traitement : `find data/ocr_texts -name "*.txt" | wc -l` doit afficher 8057. `cv_compare.py` sauvegarde chaque pli dans `data/cv_fold<k>.csv` et ignore les plis déjà faits s'il est relancé. Seule la langue anglaise (`lang="eng"`) est utilisée pour l'OCR.

## 6. Protocole expérimental

- **Splits officiels** de DocLayNet-base (train, val, test), conservés tels quels. Aucun document n'est partagé entre deux splits (voir 7.1).
- **Le jeu de test n'a pas été utilisé** pour entraîner ni pour choisir quoi que ce soit. L'OCR (un prétraitement sans apprentissage) et la réduction des images lui ont été appliqués, comme aux autres splits. Il sera évalué une seule fois, à la fin.
- **Baseline** : TF-IDF (unigrammes et bigrammes, `min_df=2`, 100 000 caractéristiques au maximum, `sublinear_tf`) puis régression logistique avec `class_weight="balanced"`. Le vocabulaire est appris sur les données d'entraînement uniquement. Les hyperparamètres sont fixés a priori, sans réglage.
- **CNN** : ResNet-18 pré-entraîné sur ImageNet, première couche adaptée à 1 canal (somme des poids RGB), images 224 × 224 en niveaux de gris, AdamW (taux d'apprentissage 3e-4, décroissance de poids 1e-4), lots de 32, **8 époques fixées à l'avance** avec décroissance cosinus, poids de classe équilibrés, augmentation légère (rotation de ±2°, translation de 2 %). La **dernière époque** est conservée : aucune sélection de la meilleure époque sur val. Hyperparamètres non réglés.
- **Métrique principale : macro-F1**, car le jeu est déséquilibré (de 364 à 2 284 pages d'entraînement par classe). Elle est calculée **par page** et **par document** (chaque document pèse alors autant, quelle que soit sa longueur). L'accuracy est donnée à titre indicatif.
- **Incertitude** : intervalles de confiance à 95 % par **rééchantillonnage de documents** (bootstrap), les pages d'un même document n'étant pas indépendantes. Les comparaisons entre modèles utilisent un **bootstrap apparié** : les deux modèles sont évalués sur les mêmes documents tirés.
- **Validation croisée comparée** : `StratifiedGroupKFold` en 5 plis sur **train et val réunis** (7 558 pages, 1 692 documents), pages d'un même document toujours dans le même pli, **mêmes plis pour tous les modèles**, une graine de CNN différente par pli. Chaque page est prédite une fois par des modèles qui n'ont pas vu son document (prédictions « hors pli »). Le test n'est pas utilisé.
- **Routage** : si l'OCR a produit moins de T « mots » (suites d'au moins 3 lettres) sur une page, on prend la prédiction du CNN, sinon celle de la baseline. Le seuil T est choisi pli par pli sur la grille {0, 10, 20, 30, 50, 75, 100, 150, 200, 300} en maximisant le macro-F1 sur les 4 autres plis, puis appliqué au pli restant.

## 7. Résultats

Les résultats de 7.2 à 7.5 portent sur le jeu de validation officiel (102 documents) et restent des estimations approximatives. Les résultats de 7.10 et 7.11 portent sur la validation croisée (1 692 documents).

### 7.1 Absence de fuite entre splits

La comparaison des noms de fichiers d'origine (`original_filename`) montre **0 document commun** entre train, val et test : les pages d'un même PDF ne sont jamais réparties entre plusieurs splits. Cette vérification détecte les doublons exacts de nom, pas un même document republié sous un autre nom.

### 7.2 Baseline TF-IDF + régression logistique

| Mesure (val, 648 pages) | Valeur |
|---|---|
| Accuracy | 0,932 |
| **Macro-F1** | **0,917** |
| IC 95 % du macro-F1 (bootstrap par document) | [0,868 ; 0,948] |
| IC 95 % de l'accuracy | [0,889 ; 0,959] |
| Validation croisée groupée (5 plis, train), macro-F1 | 0,913 ± 0,032 |

Valeurs par pli de la validation croisée (macro-F1) : 0,926 ; 0,927 ; 0,858 ; 0,953 ; 0,900. Le pli le plus faible (0,858) n'est pas expliqué à ce stade.

| Classe | Précision | Rappel | F1 | Pages |
|---|---|---|---|---|
| manuals | 0,96 | 0,98 | 0,97 | 180 |
| scientific_articles | 0,94 | 0,95 | 0,94 | 98 |
| financial_reports | 0,95 | 0,91 | 0,93 | 171 |
| laws_and_regulations | 0,96 | 0,91 | 0,93 | 117 |
| government_tenders | 1,00 | 0,82 | 0,90 | 28 |
| patents | 0,73 | 0,94 | 0,82 | 54 |

Matrice de confusion (lignes = vraie classe, colonnes = classe prédite) :

| | financial | tenders | laws | manuals | patents | scientific |
|---|---|---|---|---|---|---|
| financial_reports | 155 | 0 | 1 | 5 | 10 | 0 |
| government_tenders | 2 | 23 | 3 | 0 | 0 | 0 |
| laws_and_regulations | 6 | 0 | 106 | 1 | 1 | 3 |
| manuals | 0 | 0 | 0 | 176 | 4 | 0 |
| patents | 0 | 0 | 0 | 0 | 51 | 3 |
| scientific_articles | 0 | 0 | 0 | 1 | 4 | 93 |

**Conséquence pour les objectifs du projet.** La cible initiale du cahier des charges (macro-F1 ≥ 0,85) est déjà atteinte par la baseline. Proposition (à valider avec l'encadrant) : mesurer le **gain** des modèles image et multimodal par rapport à la baseline, avec un bootstrap apparié par document, en particulier sur les pages où l'OCR est de mauvaise qualité.

### 7.3 Où se concentrent les erreurs de la baseline

44 erreurs sur 648 pages.

- **Par document** : 19 documents sur 102 contiennent au moins une erreur, et les 5 documents les plus touchés concentrent 21 erreurs sur 44.
- **Classe « brevets »** : 19 pages sont faussement prédites « brevets » (10 rapports financiers, 4 manuels, 4 articles scientifiques, 1 texte de loi), d'où une précision de 0,73 alors que le rappel est de 0,94. La médiane de leurs mots de référence est de 69, et 9 de ces 19 pages ont moins de 50 mots. Pour les rapports financiers, ce sont presque toutes des pages quasi sans texte. Pour les manuels et les articles scientifiques, ce sont des pages riches en texte, concentrées sur deux documents (un manuel et un article) et probablement des pages de code ou de formules : cette dernière interprétation n'est pas vérifiée.
- **Pages quasi sans texte** (moins de 50 mots de référence) : accuracy de 0,622 sur 37 pages, contre 0,951 sur 611 pages avec 50 mots ou plus. Elles regroupent 14 des 44 erreurs.

### 7.4 Lien entre qualité de l'OCR et erreurs de la baseline

Le rappel de l'OCR d'une page est la part des mots de référence retrouvés (comparaison par ensemble de mots, sans tenir compte de l'ordre).

| Rappel de l'OCR sur la page | Pages | Erreurs | Taux d'erreur |
|---|---|---|---|
| référence vide | 4 | 3 | 75,0 % |
| moins de 0,5 | 78 | 14 | 17,9 % |
| de 0,5 à 0,8 | 102 | 6 | 5,9 % |
| 0,8 ou plus | 464 | 21 | 4,5 % |

En regroupant les pages à OCR mauvais (rappel inférieur à 0,5 ou référence vide), le taux d'erreur est d'environ 20,7 % (17 erreurs sur 82 pages), contre 4,8 % (27 sur 566) pour les autres. **Mais 21 des 44 erreurs (48 %) surviennent sur des pages bien lues** : l'OCR n'explique qu'une partie des erreurs. Ce tableau montre une association, pas une causalité : les pages de formules, de tableaux ou de photos sont à la fois mal lues par l'OCR et plus difficiles à classer.

### 7.5 Types de pages où l'OCR échoue (exemples examinés)

| Type de page | Observation |
|---|---|
| Photo pleine page avec citation en texte blanc | 3 mots lus sur 12 |
| Titre clair sur fond coloré, noms en très petits caractères | 26 mots lus sur 131, le titre est manquant |
| Page entièrement en chinois | l'OCR réglé sur l'anglais produit du charabia latin |
| Tableau de numéros de versions et de dates (manuel) | chiffres confondus (`5.000£`, `5.0069`) |
| Formules mathématiques (articles scientifiques) | symboles transformés en bruit |
| Page de brevet faite de formules chimiques | l'en-tête est lu, le reste est du bruit (`A1` lu `Al`, `-continued` lu `~continue d`) |

Seules quelques pages ont été regardées en image ; pour les autres, l'analyse s'appuie seulement sur le texte OCR obtenu. Les pages comportant des portraits de personnes ne sont pas reproduites dans ce dépôt.

### 7.6 Quantité de texte par catégorie et qualité de l'OCR (exploration initiale)

Quantité de texte de référence sur les 8 057 pages (aucun OCR) :

| Catégorie | Pages | Médiane de mots | Pages avec moins de 50 mots |
|---|---|---|---|
| patents | 647 | 251 | 26,0 % |
| financial_reports | 2 627 | 483 | 6,8 % |
| laws_and_regulations | 1 287 | 387 | 5,4 % |
| government_tenders | 421 | 366 | 4,0 % |
| manuals | 1 679 | 330 | 3,9 % |
| scientific_articles | 1 396 | 426,5 | 2,3 % |

Rappel et précision médians de Tesseract sur un échantillon de 30 pages par catégorie tirées dans le train (180 pages) :

| Catégorie | Rappel médian | Précision médiane |
|---|---|---|
| manuals | 0,96 | 0,96 |
| financial_reports | 0,95 | 0,97 |
| government_tenders | 0,95 | 0,97 |
| laws_and_regulations | 0,92 | 0,97 |
| scientific_articles | 0,85 | 0,93 |
| patents | 0,63 | 0,85 |

Le rappel médian est de 0,09 sur les pages de moins de 50 mots (13 pages seulement) et de 0,93 sur les autres (167 pages). Le temps d'OCR observé est de l'ordre de 0,2 à 0,9 s par page.

### 7.7 CNN (ResNet-18) sur la validation officielle

| | Macro-F1 | Accuracy | Erreurs (sur 648) | Entraînement |
|---|---|---|---|---|
| CNN, graine 0 | 0,875 | 0,892 | 70 | environ 9 min |
| CNN, graine 1 | 0,866 | 0,889 | 72 | environ 9 min |
| CNN, graine 2 | 0,849 | 0,863 | 89 | environ 10 min |
| Baseline | 0,917 | 0,932 | 44 | quelques secondes |

Erreurs selon la qualité de l'OCR (rappel de l'OCR sur la page), CNN comparé à la baseline :

| Qualité de l'OCR | Pages | CNN graine 0 | CNN graine 1 | CNN graine 2 | Baseline |
|---|---|---|---|---|---|
| référence vide | 4 | 0 | 0 | 0 | 3 |
| rappel < 0,5 | 78 | 6 | 5 | 4 | 14 |
| de 0,5 à 0,8 | 102 | 4 | 4 | 7 | 6 |
| 0,8 ou plus | 464 | 60 | 63 | 78 | 21 |

Le CNN fait trois à quatre fois moins d'erreurs que la baseline sur les pages à OCR mauvais (82 pages), et nettement plus sur les pages bien lues.

Classe par classe (graine 0) :

| Classe | Précision | Rappel | F1 |
|---|---|---|---|
| patents | 0,98 | 1,00 | 0,99 |
| scientific_articles | 0,97 | 0,96 | 0,96 |
| financial_reports | 0,87 | 0,97 | 0,92 |
| laws_and_regulations | 0,98 | 0,85 | 0,91 |
| manuals | 0,96 | 0,76 | 0,85 |
| government_tenders | 0,44 | 1,00 | 0,62 |

Matrice de confusion du CNN (graine 0, val) :

| | financial | tenders | laws | manuals | patents | scientific |
|---|---|---|---|---|---|---|
| financial_reports | 166 | 1 | 0 | 4 | 0 | 0 |
| government_tenders | 0 | 28 | 0 | 0 | 0 | 0 |
| laws_and_regulations | 10 | 5 | 100 | 1 | 0 | 1 |
| manuals | 12 | 28 | 1 | 136 | 1 | 2 |
| patents | 0 | 0 | 0 | 0 | 54 | 0 |
| scientific_articles | 2 | 1 | 1 | 0 | 0 | 94 |

Les 28 manuels pris pour des appels d'offres proviennent tous du même document (voir 7.9). Les brevets ne sont plus un « tiroir fourre-tout » : leur précision passe de 0,73 à 0,98.

**Comparaison appariée sur val (graine 0), macro-F1 du CNN moins celui de la baseline** : différence moyenne −0,029, IC 95 % [−0,135 ; +0,078] (le CNN fait mieux dans 34 % des tirages). L'intervalle contient 0 : pas de différence démontrée sur la validation officielle seule. Complémentarité sur les 648 pages : les deux ont raison sur 543, les deux se trompent sur 9, le CNN seul a raison sur 35, la baseline seule sur 61.

**Instabilité de l'entraînement.** Le score de validation chute à l'époque 2 pour les trois graines (0,761 ; 0,686 ; 0,669) avant de remonter ; la cause n'est pas identifiée. La dernière époque est conservée, sans sélection sur val.

### 7.8 Contrôle des sources (collections)

Voir la section 3. Résultat principal : chaque source n'appartient qu'à une catégorie, et aucune source n'est nouvelle en val ou en test. Les erreurs de la baseline sur val par collection (au moins 10 pages) vont de 0 % à 30,8 % : `philippine_laws` 30,8 % (13 pages), `eu_tenders` 20,0 % (25), `arxiv_doublespaced` 15,4 % (26), `ann_reports_00_04_fancy` 15,3 % (85).

### 7.9 Poids d'un document dans la validation officielle

La collection `manuals` de val ne contient qu'**un seul document** : le manuel Perl (157 pages, 24 % de val). Les erreurs sur ce document : baseline 4 sur 157, CNN 44 / 44 / 61 selon la graine (28 % à 39 %).

| Macro-F1 (accuracy) | Tous les documents | Sans le manuel Perl |
|---|---|---|
| Baseline | 0,917 (0,932) | 0,904 (0,919) |
| CNN graine 0 | 0,875 (0,892) | 0,939 (0,947) |
| CNN graine 1 | 0,866 (0,889) | 0,934 (0,943) |
| CNN graine 2 | 0,849 (0,863) | 0,930 (0,943) |

**Le classement des deux modèles s'inverse selon que ce document est gardé ou non.** Écarter ce document est une analyse de sensibilité faite après coup, pas un résultat principal (elle modifie aussi la composition de la classe `manuals`). Elle a conduit à abandonner la validation officielle seule pour comparer les modèles et à passer à la validation croisée sur train et val réunis (7.10). Les 28 pages de ce manuel prises pour des appels d'offres sont des pages de documentation technique (texte, blocs de code, titres de sections) ; pourquoi le CNN les confond avec des appels d'offres n'est pas établi.

### 7.10 Validation croisée comparée : baseline contre CNN

5 plis, 7 558 pages, 1 692 documents, mêmes plis pour les deux modèles.

| Pli | Documents | Baseline (macro-F1) | CNN (macro-F1) |
|---|---|---|---|
| 1 | 321 | 0,934 | 0,814 |
| 2 | 342 | 0,931 | 0,897 |
| 3 | 341 | 0,907 | 0,881 |
| 4 | 343 | 0,870 | 0,901 |
| 5 | 345 | 0,906 | 0,836 |
| Moyenne | | 0,910 | 0,866 |

Scores sur l'ensemble des prédictions hors pli :

| | Macro-F1 (page) | Macro-F1 (document) | Accuracy (page) | Erreurs |
|---|---|---|---|---|
| Baseline | 0,911 | 0,922 | 0,928 | 544 |
| CNN | 0,861 | 0,913 | 0,875 | 942 |

Test apparié par document (CNN moins baseline, 1 000 tirages) :

| | Différence moyenne | IC 95 % | CNN meilleur dans |
|---|---|---|---|
| Macro-F1 par page | −0,047 | [−0,090 ; −0,008] | 1 % des tirages |
| Macro-F1 par document | −0,008 | [−0,025 ; +0,008] | 16 % des tirages |

En comptant chaque page, la baseline est significativement meilleure ; en comptant chaque document, aucune différence n'est démontrée. L'avantage de la baseline vient donc surtout des documents longs.

Erreurs par collection (pages hors pli, collections choisies) :

| Collection | Pages | Documents | Erreurs baseline | Erreurs CNN |
|---|---|---|---|---|
| manuals | 1 270 | 57 | 121 (9,5 %) | 495 (39,0 %) |
| faa_regulations | 707 | 34 | 46 (6,5 %) | 164 (23,2 %) |
| ann_reports_00_04_fancy | 1 027 | 185 | 107 (10,4 %) | 53 (5,2 %) |
| arxiv_doublespaced | 393 | 107 | 24 (6,1 %) | 11 (2,8 %) |
| patents_wp | 116 | 30 | 20 (17,2 %) | 3 (2,6 %) |
| japanese_laws | 69 | 15 | 12 (17,4 %) | 1 (1,4 %) |
| russian_laws | 39 | 6 | 25 (64,1 %) | 25 (64,1 %) |

- Les collections `manuals` et `faa_regulations` représentent 26 % des pages mais 91 documents sur 1 692, et concentrent environ **70 % des erreurs du CNN** (659 sur 942) contre environ 31 % de celles de la baseline. Le défaut du CNN sur `manuals` est général : le manuel Perl ne compte que 157 des 1 270 pages de la collection.
- Le CNN est meilleur sur certaines sources (rapports annuels des années 2000, brevets, textes japonais, articles en double interligne), compatibles avec l'hypothèse qu'il aide quand le texte est difficile à lire. Les petites collections sont fragiles.
- `russian_laws` : les deux modèles échouent à 64 %. Le CNN ne règle pas le problème des langues non anglaises dans tous les cas.

### 7.11 Routage entre baseline et CNN

Règle : si l'OCR lit moins de T « mots » sur une page (suites d'au moins 3 lettres), on prend la réponse du CNN, sinon celle de la baseline. Le nombre de mots lus par l'OCR est disponible en production, contrairement au « rappel » de 7.4 qui exige un texte de référence parfait. Le seuil choisi par la procédure de 6 est **T = 10 dans les 5 plis**.

| | Macro-F1 (page) | Macro-F1 (document) | Accuracy | Erreurs |
|---|---|---|---|---|
| Baseline | 0,911 | 0,922 | 0,928 | 544 |
| CNN | 0,861 | 0,913 | 0,875 | 942 |
| **Routage** | **0,927** | **0,935** | **0,944** | **424** |
| Plafond théorique (choix parfait du bon modèle page par page) | 0,976 | 0,982 | 0,980 | 151 |

Test apparié par document (routage moins baseline, 1 000 tirages) : macro-F1 par page +0,017, IC 95 % [+0,013 ; +0,021] ; macro-F1 par document +0,013, IC 95 % [+0,008 ; +0,017]. Le routage évite 120 erreurs sur 544 (environ 22 %) ; le plafond théorique n'est pas atteignable en pratique.

**D'où vient le gain.**

- 433 pages sur 7 558 (5,7 %) sont routées vers le CNN. Sur ces pages, la baseline fait 155 erreurs et le CNN 35. Sur les autres pages, les deux systèmes sont identiques (389 erreurs).
- Le gain est concentré : **99 des 120 erreurs évitées (environ 82 %)** viennent de deux collections de rapports annuels (`ann_reports_00_04_fancy` : 107 erreurs de la baseline contre 44 avec le routage ; `ann_reports_10_14_fancy` : 52 contre 16). Viennent ensuite `faa_regulations` (46 contre 35) et `arxiv_doublespaced` (24 contre 21).
- Les pages routées de `patents_euv_sensitivity` sont nombreuses (128) mais n'apportent presque rien (3 erreurs de la baseline, 1 du CNN).

**Sensibilité au seuil** (description sur les mêmes pages ; le seuil retenu reste celui de la procédure, T = 10) :

| Seuil T | 0 | 1 | 2 | 3 | 5 | 10 | 15 | 20 | 30 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Pages routées | 0 | 142 | 191 | 226 | 308 | 433 | 491 | 533 | 619 | 759 | 1 269 |
| Erreurs | 544 | 458 | 448 | 436 | 432 | 424 | 427 | 424 | 430 | 438 | 461 |

Entre T = 3 et T = 30, le nombre d'erreurs reste entre 424 et 436 : le choix du seuil n'est pas fragile. Avec T = 1 (les 142 pages où l'OCR n'a lu aucune suite de 3 lettres), 86 des 120 erreurs sont déjà évitées.

**Erreurs restantes** (routage, collections avec le plus d'erreurs) : `manuals` 121, `faa_regulations` 35, `eu_tenders` 34, `russian_laws` 25 (sur 39 pages), `patents_wp` 20, `botswana_laws` 18, `ann_reports_10_14_fancy` 16, `philippine_laws` 14, `chinese_laws` 14 (sur 17 pages), `japanese_laws` 12. Les manuels représentent environ 29 % des erreurs restantes (121 sur 424) et ne sont pas améliorés (18 pages routées seulement). Pour les textes en russe, chinois et japonais, le routage n'apporte aucun gain : l'OCR anglais produit des suites de lettres qui comptent comme des « mots » et la page n'est pas routée. Un routage tenant compte de la langue est une piste, non testée.

**Limites de ce résultat.**

- L'intervalle de confiance ne mesure que la variation due au choix des documents. Il ne mesure ni la variation due à l'entraînement du CNN (une seule graine par pli, entraînement instable), ni celle du choix du seuil : il est optimiste.
- Légère fuite possible dans le choix du seuil : pour régler T sur 4 plis, les prédictions hors pli de ces plis ont été produites par des modèles qui avaient vu le pli restant à l'entraînement. Comme T vaut 10 dans les 5 plis, l'effet est probablement négligeable, mais il n'a pas été mesuré.
- La grille de seuils ne contenait aucune valeur entre 0 et 10 ; l'analyse de sensibilité montre que 10 n'est pas isolé.
- Les sources sont partagées entre plis : le résultat concerne de nouveaux documents de sources connues.

## 8. Limites et précautions méthodologiques

- Le « texte de référence » est la couche texte des PDF : il peut contenir du texte invisible ou intégré à des graphiques. Un rappel faible signifie que l'OCR n'a pas retrouvé ces mots, pas forcément qu'il s'est trompé.
- Le compteur `n_mots` repose sur l'expression régulière `\w+`, qui ne segmente pas correctement le chinois ou le japonais : pour ces pages, le nombre de « mots » n'est pas fiable.
- Le critère « moins de 50 mots » est trop simple : des pages riches en texte (formules, tableaux, chinois) sont aussi mal lues.
- Seulement 13 pages de l'échantillon d'exploration et 4 pages de val ont une référence vide ou quasi vide : les valeurs correspondantes (0,09 ; 75 %) sont des ordres de grandeur.
- Pour le macro-F1 du bootstrap, seules les classes présentes dans chaque tirage sont comptées : c'est une approximation.
- La validation officielle (102 documents) est dominée par un document qui change le classement des modèles : les comparaisons s'appuient sur la validation croisée (7.10, 7.11), pas sur la validation officielle seule.
- Le CNN n'a pas été optimisé : hyperparamètres non réglés, résolution de 224 × 224 qui perd les petits caractères, entraînement instable, une seule graine par pli en validation croisée. Ces points sont des pistes d'explication de ses faiblesses, pas des causes démontrées.
- Les sources sont partagées entre train, val et test : les résultats ne disent rien de la généralisation à une source jamais vue.
- Les associations observées (qualité de l'OCR et erreurs, collection et erreurs) ne sont pas des preuves de causalité.
- Les statistiques descriptives de 7.6 portent sur toutes les pages, test compris. Aucune décision de modélisation ne s'appuie sur le test.

## 9. Prochaines étapes

1. Comprendre pourquoi le CNN échoue sur les manuels et les règlements de l'aviation (39 % et 23 % d'erreurs en validation croisée).
2. Modèle multimodal (texte, positions des mots et image) ou fusion des probabilités de la baseline et du CNN, dans les mêmes conditions et avec le même test apparié. Pour la fusion, enregistrer les probabilités du CNN pendant la validation croisée.
3. Routage tenant compte de la langue (OCR multilingue ou détection de langue), pour les textes russes, chinois et japonais.
4. **Évaluation finale sur le jeu de test, une seule fois** (proposition à valider avec l'encadrant) : baseline et CNN entraînés sur train et val réunis, règle de routage figée (T = 10), plusieurs graines pour le CNN, résultats des trois systèmes côte à côte avec intervalles par document.
5. Éventuel second corpus (sous-ensemble « documents d'affaires » de RVL-CDIP) pour tester la généralisation à de nouvelles sources.
6. Démonstrateur et rapport.

## 10. Références

- B. Pfitzmann, C. Auer, M. Dolfi, A. S. Nassar, P. W. J. Staar. *DocLayNet: A Large Human-Annotated Dataset for Document-Layout Segmentation.* KDD '22. https://doi.org/10.1145/3534678.3539043
- Version réduite utilisée : https://huggingface.co/datasets/pierreguillou/DocLayNet-base
- Tesseract OCR : https://github.com/tesseract-ocr/tesseract
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016 (ResNet).

## 11. Auteurs

Binôme : [Mohamed Ali Azzouzi] et [Ourhzal Ghali] · Encadrant : [Younes Nadir] · EMSI, filière IADB.