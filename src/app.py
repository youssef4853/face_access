import pickle
import sys
import time

import cv2
import numpy as np
import torch
from PIL import Image

import access_log
from face_utils import mtcnn, embed
from tracker import FaceTracker
# ---------------- Settings ----------------
THRESHOLD = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
DETECT_WIDTH = 480      # frame is downscaled to this width for detection (faster)
PROCESS_EVERY = 3       # run detection + recognition every N frames
COOLDOWN = 5            # seconds between two log entries for the same identity
MARGIN = 20             # pixels added around the detected face
MIN_HITS = 2            # a track must be seen twice before it is logged
# ------------------------------------------

db = pickle.load(open("db/embeddings.pkl", "rb"))
names = list(db)
M = np.stack([db[n] for n in names])
access_log.init()


def crop_face(img, box):
    w, h = img.size
    x1, y1, x2, y2 = box
    x1, y1 = max(0, int(x1) - MARGIN), max(0, int(y1) - MARGIN)
    x2, y2 = min(w, int(x2) + MARGIN), min(h, int(y2) + MARGIN)
    face = img.crop((x1, y1, x2, y2)).resize((160, 160))
    arr = (np.asarray(face, dtype=np.float32) - 127.5) / 128.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def recognize(frame):
    h, w = frame.shape[:2]
    scale = DETECT_WIDTH / w
    small = cv2.resize(frame, (DETECT_WIDTH, int(h * scale)))
    boxes, _ = mtcnn.detect(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
    if boxes is None:
        return []

    boxes = boxes / scale
    full = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    embs = embed([crop_face(full, b) for b in boxes])

    results = []
    for b, e in zip(boxes, embs):
        sims = M @ e
        i = int(sims.argmax())
        score = float(sims[i])
        granted = score >= THRESHOLD
        results.append({
            "box": b.astype(int),
            "name": names[i] if granted else "Unknown",
            "score": score,
            "granted": granted,
        })
    return results


cap = cv2.VideoCapture(0)   # on Windows, if it fails, try: cv2.VideoCapture(0, cv2.CAP_DSHOW)
tracker = FaceTracker()
cap = cv2.VideoCapture(0)   # on Windows, if it fails, try: cv2.VideoCapture(0, cv2.CAP_DSHOW)
tracks, frame_id, last_logged = [], 0, {}
fps, t_prev = 0.0, time.time()
print(f"Running with threshold = {THRESHOLD}. Press Q to quit, S to save a screenshot.")

while True:
    ok, frame = cap.read()
    if not ok:
        print("Cannot read from webcam.")
        break

    # Detection + recognition + tracking (every N frames)
    if frame_id % PROCESS_EVERY == 0:
        tracks = tracker.update(recognize(frame))
        now = time.time()
        for t in tracks:
            if t.hits >= MIN_HITS and t.missed == 0 and now - last_logged.get(t.name, 0) > COOLDOWN:
                access_log.log_attempt(t.name, t.score, t.granted)
                last_logged[t.name] = now
    frame_id += 1

    # Draw boxes
    for t in tracks:
        x1, y1, x2, y2 = t.box.astype(int)
        color = (0, 200, 0) if t.granted else (0, 0, 255)
        label = f"#{t.id} {t.name.replace('_', ' ')} {t.score:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Status banner
    if tracks:
        any_granted = any(t.granted for t in tracks)
        text = "ACCESS GRANTED" if any_granted else "ACCESS DENIED"
        color = (0, 200, 0) if any_granted else (0, 0, 255)
        cv2.putText(frame, text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

    # FPS
    now = time.time()
    fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
    t_prev = now
    cv2.putText(frame, f"FPS: {fps:.1f}  thr: {THRESHOLD}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Face Access Control", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("s"):
        path = f"results/screenshot_{int(time.time())}.jpg"
        cv2.imwrite(path, frame)
        print("Saved", path)

cap.release()
cv2.destroyAllWindows()
