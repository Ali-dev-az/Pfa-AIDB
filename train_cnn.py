import sys, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from torchvision.transforms import v2
from sklearn.metrics import accuracy_score, f1_score, classification_report

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 0
EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 8   # fixé à l'avance, pas choisi sur val
BATCH, LR = 32, 3e-4
torch.manual_seed(SEED)
np.random.seed(SEED)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("Appareil :", device, "| graine :", SEED, "| époques :", EPOCHS, flush=True)

def charge(split):
    return np.load(f"data/images_224_{split}.npy"), pd.read_csv(f"data/meta_{split}.csv")

X_tr, m_tr = charge("train")
X_val, m_val = charge("val")                     # le test n'est PAS utilisé ici
classes = sorted(m_tr["doc_category"].unique())
cid = {c: i for i, c in enumerate(classes)}
y_tr = m_tr["doc_category"].map(cid).values
y_val = m_val["doc_category"].map(cid).values

MEAN, STD = 0.449, 0.226
aug = v2.RandomAffine(degrees=2, translate=(0.02, 0.02), fill=255)

class Pages(Dataset):
    def __init__(self, X, y, augmente):
        self.X, self.y, self.augmente = X, y, augmente
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).unsqueeze(0)      # uint8, 1 x 224 x 224
        if self.augmente:
            x = aug(x)
        x = (x.float() / 255 - MEAN) / STD
        return x, int(self.y[i])

# ResNet-18 pré-entraîné, adapté aux images en niveaux de gris (1 canal)
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
w = model.conv1.weight.data.sum(dim=1, keepdim=True)
model.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
model.conv1.weight.data = w
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.to(device)

counts = np.bincount(y_tr, minlength=len(classes))
poids = torch.tensor(len(y_tr) / (len(classes) * counts), dtype=torch.float32).to(device)
loss_fn = nn.CrossEntropyLoss(weight=poids)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
loader = DataLoader(Pages(X_tr, y_tr, True), batch_size=BATCH, shuffle=True, num_workers=0)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * len(loader))

def predit(X):
    model.eval()
    sortie = []
    with torch.no_grad():
        for i in range(0, len(X), 64):
            x = torch.from_numpy(X[i:i + 64]).unsqueeze(1).float().div(255).sub(MEAN).div(STD).to(device)
            sortie.append(model(x).argmax(1).cpu().numpy())
    return np.concatenate(sortie)

t0 = time.time()
for ep in range(1, EPOCHS + 1):
    model.train()
    total = 0.0
    for b, (x, y) in enumerate(loader, 1):
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item()
        if b % 50 == 0:
            print(f"  époque {ep} lot {b}/{len(loader)} | {time.time() - t0:.0f}s", flush=True)
    pred = predit(X_val)       # suivi seulement : on garde la DERNIÈRE époque
    print(f"Époque {ep}/{EPOCHS} | perte = {total / len(loader):.3f}"
          f" | val macro-F1 = {f1_score(y_val, pred, average='macro'):.3f}"
          f" | accuracy = {accuracy_score(y_val, pred):.3f} | {time.time() - t0:.0f}s", flush=True)

pred = predit(X_val)
print("\n=== Résultat final (dernière époque) ===")
print(f"Accuracy : {accuracy_score(y_val, pred):.3f} | Macro-F1 : {f1_score(y_val, pred, average='macro'):.3f}\n")
print(classification_report(y_val, pred, target_names=classes, digits=2))

res = m_val[["image", "doc_category"]].copy()
res["prediction"] = [classes[i] for i in pred]
res.to_csv(f"data/cnn_val_predictions_seed{SEED}.csv", index=False)
torch.save(model.state_dict(), f"data/cnn_resnet18_seed{SEED}.pt")

# Comparaison avec la baseline selon la qualité de l'OCR
q = pd.read_csv("data/baseline_val_ocr_quality.csv")[["image", "tranche", "prediction"]]
q = q.rename(columns={"prediction": "pred_baseline"})
r = res.merge(q, on="image")
r["erreurs_cnn"] = r["doc_category"] != r["prediction"]
r["erreurs_baseline"] = r["doc_category"] != r["pred_baseline"]
t = r.groupby("tranche").agg(pages=("erreurs_cnn", "size"),
                             erreurs_cnn=("erreurs_cnn", "sum"),
                             erreurs_baseline=("erreurs_baseline", "sum"))
print("Erreurs selon la qualité de l'OCR (CNN contre baseline) :")
print(t)
print("Total : CNN", int(r["erreurs_cnn"].sum()), "| baseline", int(r["erreurs_baseline"].sum()))
