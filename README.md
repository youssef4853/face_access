# Real-Time Facial Recognition Access Control

Open-set face recognition for access control: MTCNN detection, FaceNet-style
InceptionResnetV1 embeddings (transfer learning), cosine-similarity matching
with a threshold, a live OpenCV interface and a SQLite access log.

## Results (LFW, 770 test images: 250 genuine, 520 impostors)

| Backbone | AUC | Accuracy | F1 | FAR | FRR | Latency / face (CPU) |
|---|---|---|---|---|---|---|
| vggface2 | 0.9999 | 0.997 | 0.996 | 0.002 | 0.004 | 190 ms |
| casia-webface | 0.9979 | 0.995 | 0.992 | 0.002 | 0.012 | 193 ms |

Decision threshold: 0.6 (data-optimal value: 0.594).

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Linux/Mac: source venv/bin/activate
pip install torch torchvision opencv-python numpy scikit-learn matplotlib pillow
pip install facenet-pytorch --no-deps
```

## Usage

```bash
python src/prepare_data.py       # download LFW, build enroll/test splits
python src/capture.py <name> 15  # optional: enroll yourself with the webcam
python src/build_db.py           # build the identity gallery
python src/evaluate.py           # metrics, figures, latency
python src/app.py 0.6            # live app (Q quit, S screenshot)
python src/access_log.py         # show the latest access attempts
```

Do not re-run `prepare_data.py` after enrolling yourself: it deletes `dataset/`.

## Structure

- `src/` code (data, enrollment, app, evaluation, log)
- `dataset/` enrollment and test images (not versioned)
- `db/` identity embeddings
- `logs/` SQLite access log
- `results/` figures and `metrics.json`

## Limitations

No liveness detection (photo/screen attacks possible), small LFW images,
threshold selected on the test data, frozen backbone (no fine-tuning).
Face data is biometric data: use only with informed consent.
