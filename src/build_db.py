import glob
import os
import pickle

import numpy as np
from PIL import Image

from face_utils import face_tensor, embed

ROOT = "dataset/enroll"
db = {}

for person in sorted(os.listdir(ROOT)):
    files = sorted(glob.glob(os.path.join(ROOT, person, "*.jpg")))
    tensors, detected = [], 0
    for f in files:
        t, ok = face_tensor(Image.open(f).convert("RGB"))
        tensors.append(t)
        detected += int(ok)

    emb = embed(tensors)
    mean = emb.mean(axis=0)
    mean /= np.linalg.norm(mean)
    db[person] = mean
    print(f"{person:28s} images={len(files):3d}  faces detected={detected}")

os.makedirs("db", exist_ok=True)
with open("db/embeddings.pkl", "wb") as f:
    pickle.dump(db, f)

print(f"\nSaved {len(db)} identities to db/embeddings.pkl")
