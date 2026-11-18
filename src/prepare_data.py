import os
import shutil
import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

SEED = 42
N_AUTHORIZED = 10        # people allowed to enter
N_ENROLL = 5             # photos used to enroll each person
MAX_PER_PERSON = 30      # cap per authorized person
MAX_UNKNOWN_IMGS = 10    # photos per impostor

rng = np.random.default_rng(SEED)

print("Downloading LFW (first time only, ~200 MB)...")
lfw = fetch_lfw_people(min_faces_per_person=20, resize=1.0, color=True)

images = lfw.images
if images.max() <= 1.0:          # sklearn may return values in [0, 1]
    images = images * 255
images = images.astype(np.uint8)
targets = lfw.target
names = lfw.target_names
counts = np.bincount(targets)

# People with enough photos can be authorized; everyone else is an impostor
candidates = [i for i, c in enumerate(counts) if c >= MAX_PER_PERSON]
authorized = rng.choice(candidates, size=N_AUTHORIZED, replace=False)
unknown = [i for i in range(len(names)) if i not in authorized]

# Clean old dataset
if os.path.exists("dataset"):
    shutil.rmtree("dataset")

def save(img, folder, name, idx):
    os.makedirs(folder, exist_ok=True)
    safe = name.replace(" ", "_")
    Image.fromarray(img).save(os.path.join(folder, f"{safe}_{idx:03d}.jpg"))

# Authorized people: enroll + genuine test images
for p in authorized:
    name = names[p]
    idxs = rng.permutation(np.where(targets == p)[0])[:MAX_PER_PERSON]
    for k, i in enumerate(idxs):
        folder = "dataset/enroll" if k < N_ENROLL else "dataset/test_known"
        save(images[i], os.path.join(folder, name.replace(" ", "_")), name, k)

# Unknown people: impostor test images
for p in unknown:
    name = names[p]
    idxs = rng.permutation(np.where(targets == p)[0])[:MAX_UNKNOWN_IMGS]
    for k, i in enumerate(idxs):
        save(images[i], os.path.join("dataset/test_unknown", name.replace(" ", "_")), name, k)

# Summary
def count(root):
    return sum(len(f) for _, _, f in os.walk(root))

print("\nAuthorized people:", [names[p] for p in authorized])
print("Enroll images      :", count("dataset/enroll"))
print("Genuine test images:", count("dataset/test_known"))
print("Impostor images    :", count("dataset/test_unknown"), f"({len(unknown)} people)")
