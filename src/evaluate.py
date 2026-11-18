import glob
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1
from PIL import Image
from sklearn.metrics import auc, roc_curve

from face_utils import face_tensor, mtcnn, device

MODELS = ["vggface2", "casia-webface"]   # first one is the main model
os.makedirs("results", exist_ok=True)


# ---------- data loading ----------
def load_folder(root):
    labels, tensors, detected = [], [], 0
    for f in sorted(glob.glob(os.path.join(root, "*", "*.jpg"))):
        t, ok = face_tensor(Image.open(f).convert("RGB"))
        labels.append(os.path.basename(os.path.dirname(f)))
        tensors.append(t)
        detected += int(ok)
    print(f"{root}: {len(tensors)} images, MTCNN detected {detected}")
    return labels, tensors


@torch.no_grad()
def embed_all(model, tensors, bs=64):
    out = []
    for i in range(0, len(tensors), bs):
        batch = torch.stack(tensors[i:i + bs]).to(device)
        e = torch.nn.functional.normalize(model(batch), p=2, dim=1)
        out.append(e.cpu().numpy())
    return np.concatenate(out)


def build_gallery(model, labels, tensors):
    E = embed_all(model, tensors)
    labels = np.array(labels)
    names = sorted(set(labels))
    G = []
    for n in names:
        m = E[labels == n].mean(axis=0)
        G.append(m / np.linalg.norm(m))
    return names, np.stack(G)


# ---------- evaluation ----------
def evaluate(model_name, enroll, known, unknown):
    print(f"\n===== {model_name} =====")
    model = InceptionResnetV1(pretrained=model_name).eval().to(device)
    names, G = build_gallery(model, *enroll)

    k_labels = np.array(known[0])
    sk = embed_all(model, known[1]) @ G.T
    su = embed_all(model, unknown[1]) @ G.T
    best_k, id_k = sk.max(1), sk.argmax(1)
    best_u, id_u = su.max(1), su.argmax(1)

    y_true = np.r_[np.ones(len(best_k)), np.zeros(len(best_u))]   # 1 = authorized
    scores = np.r_[best_k, best_u]
    fpr, tpr, thr = roc_curve(y_true, scores)
    roc_auc = float(auc(fpr, tpr))

    def metrics_at(t):
        pred = scores >= t
        tp = int((pred & (y_true == 1)).sum())
        fp = int((pred & (y_true == 0)).sum())
        fn = int((~pred & (y_true == 1)).sum())
        tn = int((~pred & (y_true == 0)).sum())
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        id_ok = ((np.array(names)[id_k] == k_labels) & (best_k >= t)).mean()
        return {
            "threshold": round(float(t), 3),
            "accuracy": (tp + tn) / len(y_true),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "FAR": fp / max(fp + tn, 1),    # impostors wrongly accepted
            "FRR": fn / max(fn + tp, 1),    # authorized people wrongly rejected
            "identification_acc": float(id_ok),
        }

    youden = float(thr[(tpr - fpr).argmax()])
    eer = float(thr[np.nanargmin(np.abs((1 - tpr) - fpr))])
    ok = np.where(fpr <= 0.01)[0]
    far1 = float(thr[ok[-1]])
    points = {"fixed 0.5": 0.5, "fixed 0.6": 0.6, "youden": youden,
              "EER": eer, "FAR<=1%": far1}

    res = {"auc": roc_auc, "points": {k: metrics_at(v) for k, v in points.items()}}

    print(f"AUC = {roc_auc:.4f}")
    print(f"{'point':10s} {'thr':>6s} {'acc':>6s} {'prec':>6s} {'recall':>6s} "
          f"{'F1':>6s} {'FAR':>6s} {'FRR':>6s} {'ID-acc':>7s}")
    for k, m in res["points"].items():
        print(f"{k:10s} {m['threshold']:6.3f} {m['accuracy']:6.3f} {m['precision']:6.3f} "
              f"{m['recall']:6.3f} {m['f1']:6.3f} {m['FAR']:6.3f} {m['FRR']:6.3f} "
              f"{m['identification_acc']:7.3f}")

    extra = dict(fpr=fpr, tpr=tpr, auc=roc_auc, names=names, k_labels=k_labels,
                 best_k=best_k, id_k=id_k, best_u=best_u, id_u=id_u, youden=youden)
    return res, extra


# ---------- latency ----------
def benchmark(model_name, n=30):
    model = InceptionResnetV1(pretrained=model_name).eval().to(device)
    files = glob.glob("dataset/enroll/*/*.jpg")
    best = max(files, key=lambda f: Image.open(f).size[0] * Image.open(f).size[1])
    img = Image.open(best).convert("RGB")
    w, h = img.size
    small = img.resize((480, int(h * 480 / w)))          # same as the app
    face, _ = face_tensor(small)
    G = np.random.randn(11, 512).astype(np.float32)
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)

    td, te, tm = [], [], []
    for i in range(n + 3):
        t0 = time.perf_counter(); mtcnn.detect(small); sync()
        t1 = time.perf_counter(); e = embed_all(model, [face])[0]; sync()
        t2 = time.perf_counter(); (G @ e).argmax()
        t3 = time.perf_counter()
        if i >= 3:                                        # skip warm-up
            td.append(t1 - t0); te.append(t2 - t1); tm.append(t3 - t2)

    det, emb, mat = (1000 * np.mean(x) for x in (td, te, tm))
    total = det + emb + mat
    return {"detection_ms": det, "embedding_ms": emb, "matching_ms": mat,
            "total_ms": total, "pipeline_fps": 1000 / total}


# ---------- plots ----------
def plot_roc(extras):
    plt.figure(figsize=(6, 5))
    for m, ex in extras.items():
        plt.plot(ex["fpr"], ex["tpr"], label=f"{m} (AUC={ex['auc']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
    plt.xlabel("False Accept Rate"); plt.ylabel("True Accept Rate")
    plt.title("ROC curve"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("results/roc_curves.png", dpi=150); plt.close()


def plot_scores(ex, t, model_name):
    plt.figure(figsize=(7, 4))
    plt.hist(ex["best_k"], bins=40, alpha=0.6, label="authorized (genuine)")
    plt.hist(ex["best_u"], bins=40, alpha=0.6, label="unknown (impostor)")
    plt.axvline(t, color="k", linestyle="--", label=f"threshold {t:.2f}")
    plt.xlabel("Best cosine similarity"); plt.ylabel("Count")
    plt.title(f"Score distribution ({model_name})"); plt.legend(); plt.tight_layout()
    plt.savefig("results/score_distribution.png", dpi=150); plt.close()


def plot_confusion(ex, t, model_name):
    names = ex["names"]
    rows = sorted(set(ex["k_labels"])) + ["UNKNOWN (impostor)"]
    cols = names + ["DENIED"]
    cm = np.zeros((len(rows), len(cols)), int)
    for lab, i, s in zip(ex["k_labels"], ex["id_k"], ex["best_k"]):
        cm[rows.index(lab), i if s >= t else len(names)] += 1
    for i, s in zip(ex["id_u"], ex["best_u"]):
        cm[len(rows) - 1, i if s >= t else len(names)] += 1

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("_", " ") for c in cols], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r.replace("_", " ") for r in rows], fontsize=7)
    for (i, j), v in np.ndenumerate(cm):
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix ({model_name}, threshold {t:.2f})")
    fig.tight_layout(); fig.savefig("results/confusion_matrix.png", dpi=150); plt.close(fig)


# ---------- main ----------
if __name__ == "__main__":
    enroll = load_folder("dataset/enroll")
    known = load_folder("dataset/test_known")
    unknown = load_folder("dataset/test_unknown")

    all_res, extras = {}, {}
    for m in MODELS:
        res, ex = evaluate(m, enroll, known, unknown)
        res["latency"] = benchmark(m)
        all_res[m], extras[m] = res, ex

    main = MODELS[0]
    plot_roc(extras)
    plot_scores(extras[main], extras[main]["youden"], main)
    plot_confusion(extras[main], extras[main]["youden"], main)

    print("\n===== Accuracy vs latency (at Youden threshold) =====")
    print(f"{'backbone':15s} {'AUC':>6s} {'acc':>6s} {'F1':>6s} {'total ms':>9s} {'FPS':>6s}")
    for m, r in all_res.items():
        p, l = r["points"]["youden"], r["latency"]
        print(f"{m:15s} {r['auc']:6.3f} {p['accuracy']:6.3f} {p['f1']:6.3f} "
              f"{l['total_ms']:9.1f} {l['pipeline_fps']:6.1f}")

    with open("results/metrics.json", "w") as f:
        json.dump(all_res, f, indent=2)
    print("\nSaved: results/metrics.json, roc_curves.png, score_distribution.png, confusion_matrix.png")
