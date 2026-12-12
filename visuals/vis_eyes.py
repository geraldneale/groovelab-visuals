"""Find a pair of human eyes (with or without glasses) in a picture, for the eye zoom.

Uses OpenCV's classic face and eye detectors. Their data files are in cascades/
(from OpenCV 4.x, Intel License Agreement, see the header in each file), so this works
with any opencv-python version, including 5.x, which no longer ships them.

Finding eyes takes a moment per picture, so EyeFinder does it on a background thread and
keeps the answers in eyes.json in the show folder; the show never waits for it.
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

CASCADES = Path(__file__).resolve().parent / "cascades"
DETECT_SIDE = 900  # pictures are shrunk to this for detection: plenty, and quick


def pick_eye_pair(face, eyes):
    """From eye boxes (x, y, w, h) found inside one face box, the best left and right eye,
    or None. Eyes must be in the top 60% of the face, one each side of its middle, about
    level and about the same size."""
    fx, fy, fw, fh = face
    mid = fx + fw / 2
    ok = [e for e in eyes if e[1] + e[3] / 2 < fy + 0.6 * fh and e[2] > fw * 0.1 and e[2] < fw * 0.5]
    left = [e for e in ok if e[0] + e[2] / 2 < mid]
    right = [e for e in ok if e[0] + e[2] / 2 >= mid]
    if not left or not right:
        return None
    a, b = max(left, key=lambda e: e[2]), max(right, key=lambda e: e[2])
    if abs((a[1] + a[3] / 2) - (b[1] + b[3] / 2)) > 0.2 * fh:
        return None
    if max(a[2], b[2]) > 2.0 * min(a[2], b[2]):
        return None
    return a, b


def eyes_box(a, b, img_w, img_h):
    """Both eyes as (cx, cy, w, h), fractions of the picture (y down from the top), with
    some room round them so they fill the screen without being cut off."""
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    w, h = (x1 - x0) * 1.5, max((y1 - y0) * 1.5, (x1 - x0) * 0.5)
    return ((x0 + x1) / 2 / img_w, (y0 + y1) / 2 / img_h, w / img_w, h / img_h)


class _Detector:
    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.face = cv2.CascadeClassifier(str(CASCADES / "haarcascade_frontalface_default.xml"))
        self.eye_kinds = [cv2.CascadeClassifier(str(CASCADES / n))
                          for n in ("haarcascade_eye_tree_eyeglasses.xml", "haarcascade_eye.xml")]
        if self.face.empty() or any(c.empty() for c in self.eye_kinds):
            raise RuntimeError(f"eye zoom: could not load the detector files in {CASCADES}")

    def find(self, path):
        from PIL import Image, ImageOps
        import numpy as np
        img = ImageOps.exif_transpose(Image.open(path)).convert("L")  # same way up as on screen
        w0, h0 = img.size
        img.thumbnail((DETECT_SIDE, DETECT_SIDE))
        gray = self.cv2.equalizeHist(np.asarray(img))
        h, w = gray.shape
        side = min(w, h)
        faces = self.face.detectMultiScale(gray, 1.1, 6, minSize=(side // 8, side // 8))
        for f in sorted((tuple(int(v) for v in f) for f in faces), key=lambda f: -f[2]):
            fx, fy, fw, fh = f
            roi = gray[fy:fy + fh, fx:fx + fw]
            found = []
            for c in self.eye_kinds:
                for e in c.detectMultiScale(roi, 1.1, 4, minSize=(max(4, fw // 10),) * 2):
                    found.append((fx + int(e[0]), fy + int(e[1]), int(e[2]), int(e[3])))
            pair = pick_eye_pair(f, found)
            if pair:
                return eyes_box(*pair, w, h)
        return None


def box_from_clicks(left, right, img_w, img_h):
    """Eyes marked by two clicks (x, y as fractions of the picture, y down from the top),
    as the same (cx, cy, w, h) box the detector gives."""
    (x1, y1), (x2, y2) = [(x * img_w, y * img_h) for x, y in (left, right)]
    e = 0.45 * max(1.0, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5)  # an eye is about this wide
    a, b = (x1 - e / 2, y1 - e / 2, e, e), (x2 - e / 2, y2 - e / 2, e, e)
    return eyes_box(a, b, img_w, img_h)


def file_key(path):
    st = Path(path).stat()
    return f"{Path(path).name}|{st.st_size}"


class EyeFinder:
    """lookup(path) answers at once: a box, or None (no eyes, or not looked at yet; then it
    is looked at in the background). want(paths) queues pictures ahead of time."""

    def __init__(self, cache_path, detect=None):
        self.cache_path = Path(cache_path)
        self.known = {}
        try:
            self.known = json.loads(self.cache_path.read_text())
        except (OSError, ValueError):
            pass
        self._detect = detect
        self._queued = set()
        self._q = queue.Queue()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def lookup(self, path):
        try:
            key = file_key(path)
        except OSError:
            return None
        with self._lock:
            if key in self.known:
                box = self.known[key]
                return tuple(box) if box else None
            if key not in self._queued:
                self._queued.add(key)
                self._q.put((key, Path(path)))
        return None

    def set(self, path, box):
        """Eyes marked by hand (box, or None for "no eyes here"); kept like a found box."""
        with self._lock:
            self.known[file_key(path)] = list(box) if box else None
        self._save()

    def want(self, paths):
        for p in paths:
            self.lookup(p)

    def wait(self):
        """For tests: block until everything queued has been looked at."""
        self._q.join()

    def _run(self):
        while True:
            key, path = self._q.get()
            try:
                if self._detect is None:
                    self._detect = _Detector().find
                box = self._detect(path)
            except Exception as e:  # a broken file or no detector: treat as no eyes
                print(f"eye zoom: skipped {path.name} ({e})")
                box = None
            with self._lock:
                if key not in self.known:  # a hand marking made meanwhile wins
                    self.known[key] = list(box) if box else None
            self._save()
            self._q.task_done()

    def _save(self):
        with self._lock:
            data = json.dumps(self.known, indent=0)
            try:
                tmp = self.cache_path.with_suffix(".tmp")
                tmp.write_text(data)
                tmp.replace(self.cache_path)
            except OSError:
                pass
