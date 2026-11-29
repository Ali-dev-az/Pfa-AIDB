import pathlib, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.transforms import v2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

SEED, EPOCHS, BATCH, LR = 0, 8, 32, 3e-4
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# train + val réunis ; le test n'est PAS utilisé
X = np.concatenate([np.load("data/images_224_train.npy"), np.load("data/images_224_val.npy")])
meta = pd.concat([pd.read_csv("data/meta_train.csv").assign(split="train"),
                  pd.read_csv("data/meta_val.csv").assign(split="val")], ignore_index=True)
assert len(X) == len(meta)
meta["texte"] = [(pathlib.Path("data/ocr_texts") / s / (pathlib.Path(p).stem + ".txt")).read_text(errors="ignore")
                 for p, s in zip(meta["image"], meta["split"])]
classes = sorted(meta["doc_category"].unique())
y = meta["doc_category"].map({c: i for i, c in enumerate(classes)}).values
print("Pages :", len(meta), "| documents :", meta["doc_name"].nunique(), "| appareil :", device, flush=True)

folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0).split(meta, y, groups=meta["doc_name"]))

def pred_baseline(i_tr, i_te):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
    clf.fit(vec.fit_transform(meta["texte"].values[i_tr]), y[i_tr])
    return clf.predict(vec.transform(meta["texte"].values[i_te]))

MEAN, STD = 0.449, 0.226
aug = v2.RandomAffine(degrees=2, translate=(0.02, 0.02), fill=255)

class Pages(Dataset):
    def __init__(self, X, y):
        self.X, self.y = X, y
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        x = aug(torch.from_numpy(self.X[i]).unsqueeze(0))
        return (x.float() / 255 - MEAN) / STD, int(self.y[i])

def pred_cnn(i_tr, i_te):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    w = model.conv1.weight.data.sum(dim=1, keepdim=True)
    model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    model.conv1.weight.data = w
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    counts = np.bincount(y[i_tr], minlength=len(classes))
    poids = torch.tensor(len(i_tr) / (len(classes) * counts), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=poids)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    loader = DataLoader(Pages(X[i_tr], y[i_tr]), batch_size=BATCH, shuffle=True, num_workers=0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(loader))
    for ep in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        print(f"    époque {ep}/{EPOCHS} | perte = {tot / len(loader):.3f}", flush=True)
    model.eval()
    Xte, out = X[i_te], []
    with torch.no_grad():
        for j in range(0, len(Xte), 64):
            xb = torch.from_numpy(Xte[j:j + 64]).unsqueeze(1).float().div(255).sub(MEAN).div(STD).to(device)
            out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)

for k, (i_tr, i_te) in enumerate(folds, 1):
    sortie = pathlib.Path(f"data/cv_fold{k}.csv")
    if sortie.exists():
        print(f"Pli {k}/5 déjà fait, ignoré", flush=True)
        continue
    t0 = time.time()
    torch.manual_seed(SEED + k)
    np.random.seed(SEED + k)
    print(f"Pli {k}/5 : {len(i_tr)} pages d'entraînement, {len(i_te)} pages de test,"
          f" {meta['doc_name'].values[i_te].size and len(set(meta['doc_name'].values[i_te]))} documents", flush=True)
    pb = pred_baseline(i_tr, i_te)
    pc = pred_cnn(i_tr, i_te)
    d = meta.loc[i_te, ["image", "split", "doc_category", "doc_name"]].copy()
    d["fold"] = k
    d["pred_base"] = [classes[i] for i in pb]
    d["pred_cnn"] = [classes[i] for i in pc]
    d.to_csv(sortie, index=False)
    print(f"Pli {k}/5 terminé en {time.time() - t0:.0f}s | macro-F1 baseline = {f1_score(y[i_te], pb, average='macro'):.3f}"
          f" | CNN = {f1_score(y[i_te], pc, average='macro'):.3f}", flush=True)
print("Terminé.")
