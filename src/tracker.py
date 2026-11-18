from collections import Counter, deque

import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Track:
    def __init__(self, tid, det, window):
        self.id = tid
        self.box = np.array(det["box"], dtype=float)
        self.votes = deque(maxlen=window)
        self.hits = 0
        self.missed = 0
        self._add(det)

    def _add(self, det):
        self.votes.append((det["name"], det["score"]))
        self.hits += 1
        self.missed = 0

    def update(self, det, alpha):
        self.box = alpha * np.array(det["box"], dtype=float) + (1 - alpha) * self.box
        self._add(det)

    @property
    def name(self):
        counts = Counter(n for n, _ in self.votes)
        top = max(counts.values())
        winners = [n for n, c in counts.items() if c == top]
        return "Unknown" if "Unknown" in winners else winners[0]

    @property
    def score(self):
        return float(np.mean([s for n, s in self.votes if n == self.name]))

    @property
    def granted(self):
        return self.name != "Unknown"


class FaceTracker:
    def __init__(self, iou_thr=0.3, max_missed=4, window=5, alpha=0.6):
        self.iou_thr, self.max_missed = iou_thr, max_missed
        self.window, self.alpha = window, alpha
        self.tracks, self.next_id = [], 1

    def update(self, detections):
        pairs = sorted(
            ((iou(t.box, d["box"]), ti, di)
             for ti, t in enumerate(self.tracks) for di, d in enumerate(detections)),
            reverse=True,
        )
        used_t, used_d = set(), set()
        for overlap, ti, di in pairs:
            if overlap < self.iou_thr:
                break
            if ti in used_t or di in used_d:
                continue
            self.tracks[ti].update(detections[di], self.alpha)
            used_t.add(ti)
            used_d.add(di)

        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1
        for di, d in enumerate(detections):
            if di not in used_d:
                self.tracks.append(Track(self.next_id, d, self.window))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return [t for t in self.tracks if t.missed <= 2]    # boxes shown on screen
