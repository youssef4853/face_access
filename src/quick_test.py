import glob
import pickle
import random

import numpy as np
from PIL import Image

from face_utils import face_tensor, embed

db = pickle.load(open("db/embeddings.pkl", "rb"))
names = list(db)
M = np.stack([db[n] for n in names])


def identify(path):
    t, _ = face_tensor(Image.open(path).convert("RGB"))
    e = embed([t])[0]
    sims = M @ e                 # cosine similarity (vectors are normalized)
    i = int(sims.argmax())
    return names[i], float(sims[i])


random.seed(0)
known = random.sample(glob.glob("dataset/test_known/*/*.jpg"), 6)
unknown = random.sample(glob.glob("dataset/test_unknown/*/*.jpg"), 6)

for label, files in [("KNOWN", known), ("UNKNOWN", unknown)]:
    print(f"\n--- {label} test images ---")
    for f in files:
        name, score = identify(f)
        truth = f.split("/")[-2] if "/" in f else f.split("\\")[-2]
        print(f"truth={truth:25s} -> best={name:25s} score={score:.3f}")
