import copy
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.datasets import fetch_lfw_people
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

MODE = sys.argv[1] if len(sys.argv) > 1 else "finetune"   # "head" or "finetune"
IMG, BATCH, MAX_EPOCHS, PATIENCE, SEED, CAP = 128, 32, 20, 5, 42, 100
ARCHS = ["mobilenet_v2", "resnet50", "vgg19"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEED)
np.random.seed(SEED)
os.makedirs("results", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------- data ----------------
lfw = fetch_lfw_people(min_faces_per_person=70, resize=1.0, color=True)
imgs = lfw.images
if imgs.max() <= 1.0:
    imgs = imgs * 255
imgs = imgs.astype(np.uint8)
class_names = [n.replace(" ", "_") for n in lfw.target_names]

rng = np.random.default_rng(SEED)
keep = np.concatenate([
    rng.permutation(np.where(lfw.target == c)[0])[:CAP] for c in range(len(class_names))
])
X, y = imgs[keep], lfw.target[keep]

idx = np.arange(len(y))
tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=SEED)
print(f"Classes ({len(class_names)}): {class_names}")
print(f"Train {len(tr)} | Validation {len(va)} | Test {len(te)}")

norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])   # ImageNet mean/std
train_tfm = T.Compose([
    T.Resize((IMG, IMG)),
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.RandomAffine(0, translate=(0.05, 0.05)),
    T.ColorJitter(brightness=0.3, contrast=0.3),
    T.RandomApply([T.GaussianBlur(3, (0.1, 1.0))], p=0.2),
    T.ToTensor(), norm,
    T.RandomErasing(p=0.25, scale=(0.02, 0.1)),               # partial occlusion
])
eval_tfm = T.Compose([T.Resize((IMG, IMG)), T.ToTensor(), norm])


class FaceSet(Dataset):
    def __init__(self, ids, tfm):
        self.ids, self.tfm = ids, tfm

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        j = self.ids[i]
        return self.tfm(Image.fromarray(X[j])), int(y[j])


train_loader = DataLoader(FaceSet(tr, train_tfm), batch_size=BATCH, shuffle=True)
val_loader = DataLoader(FaceSet(va, eval_tfm), batch_size=BATCH)
test_loader = DataLoader(FaceSet(te, eval_tfm), batch_size=BATCH)
crit = nn.CrossEntropyLoss()


# ---------------- models ----------------
def build(name, n_classes):
    if name == "mobilenet_v2":
        m = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, n_classes))
        head, last = m.classifier, m.features[-3:]
    elif name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n_classes))
        head, last = m.fc, m.layer4
    else:  # vgg19
        m = models.vgg19(weights=models.VGG19_Weights.DEFAULT)
        m.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, n_classes))
        head, last = m.classifier, m.features[28:]       # last conv block

    for p in m.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = True
    groups = [{"params": list(head.parameters()), "lr": 1e-3}]
    if MODE == "finetune":
        for p in last.parameters():
            p.requires_grad = True
        groups.append({"params": list(last.parameters()), "lr": 1e-4})
    return m, groups


def set_train(m):
    m.train()
    for mod in m.modules():           # keep frozen BatchNorm layers in eval mode
        if isinstance(mod, nn.BatchNorm2d) and not any(p.requires_grad for p in mod.parameters()):
            mod.eval()


def run_epoch(m, loader, opt=None):
    train = opt is not None
    set_train(m) if train else m.eval()
    total_loss = correct = n = 0
    with torch.set_grad_enabled(train):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = m(xb)
            loss = crit(out, yb)
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            total_loss += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            n += len(yb)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(m, loader):
    m.eval()
    preds, truth = [], []
    for xb, yb in loader:
        preds.append(m(xb.to(device)).argmax(1).cpu().numpy())
        truth.append(yb.numpy())
    return np.concatenate(preds), np.concatenate(truth)


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def train_one(name):
    print(f"\n===== {name} ({MODE}) =====")
    m, groups = build(name, len(class_names))
    m.to(device)
    opt = torch.optim.Adam(groups)
    n_total = sum(p.numel() for p in m.parameters())
    n_train = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f"Parameters: {n_total/1e6:.2f} M total, {n_train/1e6:.2f} M trainable")

    hist = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best, best_state, wait, t0 = float("inf"), None, 0, time.time()
    for ep in range(1, MAX_EPOCHS + 1):
        trl, tra = run_epoch(m, train_loader, opt)
        vl, vac = run_epoch(m, val_loader)
        for k, v in zip(hist, (trl, vl, tra, vac)):
            hist[k].append(v)
        print(f"epoch {ep:2d}  train loss {trl:.3f} acc {tra:.3f} | val loss {vl:.3f} acc {vac:.3f}")
        if vl < best - 1e-4:
            best, best_state, wait = vl, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                print("Early stopping.")
                break
    train_min = (time.time() - t0) / 60
    m.load_state_dict(best_state)
    torch.save(best_state, f"models/{name}_{MODE}.pt")

    pred, truth = predict(m, test_loader)
    acc = float((pred == truth).mean())
    p, r, f1, _ = precision_recall_fscore_support(truth, pred, average="macro", zero_division=0)

    x = torch.randn(1, 3, IMG, IMG).to(device)          # latency with batch size = 1
    times = []
    with torch.no_grad():
        for i in range(33):
            t1 = time.perf_counter(); m(x); sync()
            if i >= 3:
                times.append(time.perf_counter() - t1)
    latency = 1000 * float(np.mean(times))

    print(f"TEST: acc {acc:.3f}  precision {p:.3f}  recall {r:.3f}  F1 {f1:.3f}  "
          f"latency {latency:.1f} ms  train time {train_min:.1f} min")
    return {
        "mode": MODE, "params_M": n_total / 1e6, "trainable_M": n_train / 1e6,
        "epochs_run": len(hist["train_loss"]), "train_minutes": train_min,
        "test_accuracy": acc, "precision_macro": float(p), "recall_macro": float(r),
        "f1_macro": float(f1), "latency_ms": latency,
        "history": hist, "y_pred": pred.tolist(), "y_true": truth.tolist(),
    }


# ---------------- plots ----------------
def plot_curves(results):
    names = list(results)
    fig, axes = plt.subplots(2, len(names), figsize=(5 * len(names), 7), squeeze=False)
    for j, n in enumerate(names):
        h = results[n]["history"]
        ep = range(1, len(h["train_loss"]) + 1)
        axes[0][j].plot(ep, h["train_loss"], label="train")
        axes[0][j].plot(ep, h["val_loss"], label="validation")
        axes[0][j].set_title(f"{n}: loss")
        axes[1][j].plot(ep, h["train_acc"], label="train")
        axes[1][j].plot(ep, h["val_acc"], label="validation")
        axes[1][j].set_title(f"{n}: accuracy")
        for i in (0, 1):
            axes[i][j].set_xlabel("epoch"); axes[i][j].legend(); axes[i][j].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"results/training_curves_{MODE}.png", dpi=150)
    plt.close(fig)


def plot_confusion(res, name):
    cm = confusion_matrix(res["y_true"], res["y_pred"])
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels(class_names, fontsize=7)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, v, ha="center", va="center", fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix: {name} ({MODE})")
    fig.tight_layout()
    fig.savefig(f"results/classifier_confusion_{MODE}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    results = {}
    for a in ARCHS:
        results[a] = train_one(a)

    plot_curves(results)
    best = max(results, key=lambda k: results[k]["f1_macro"])
    plot_confusion(results[best], best)

    print(f"\n===== Summary ({MODE}) =====")
    print(f"{'model':14s} {'params M':>9s} {'epochs':>6s} {'acc':>6s} {'prec':>6s} "
          f"{'recall':>6s} {'F1':>6s} {'ms':>7s} {'min':>6s}")
    for n, r in results.items():
        print(f"{n:14s} {r['params_M']:9.2f} {r['epochs_run']:6d} {r['test_accuracy']:6.3f} "
              f"{r['precision_macro']:6.3f} {r['recall_macro']:6.3f} {r['f1_macro']:6.3f} "
              f"{r['latency_ms']:7.1f} {r['train_minutes']:6.1f}")
    print("Best model by macro F1:", best)

    with open(f"results/classifier_results_{MODE}.json", "w") as f:
        json.dump(results, f, indent=2)
