"""Image and video sources for the visuals engine.

Each source exposes .frame, an RGB uint8 numpy array flipped bottom row first
(OpenGL texture order), and update(dt, rate) which returns True when the
frame changed and needs uploading.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageOps

try:
    import cv2
except ImportError:  # clips are optional
    cv2 = None

MAX_IMAGE_SIDE = 4096  # keeps big GIMP exports inside GPU texture limits


def is_colorless(frame, limit=12, share=98):
    """True only for black and white pictures: 98% of pixels are essentially gray (their
    strongest and weakest color channels within 12 of 255). Faint sepia or muted art keeps
    its own colors; a small colored signature doesn't stop a black and white piece counting."""
    f = np.asarray(frame)
    if f.ndim != 3 or f.size == 0:
        return False
    step = max(1, int((f.shape[0] * f.shape[1] / 40000) ** 0.5))  # a sample is plenty
    s = f[::step, ::step].astype(np.int16)
    chroma = s.max(axis=2) - s.min(axis=2)
    return float(np.percentile(chroma, share)) <= limit


def blackout_ranks(frame, share=0.34, rng=None, max_side=2048, cores=False):
    """For the blackout: find the flat cells of a picture (areas of steady color between
    lines, like a Mondrian grid) and pick about `share` of them, in random order. Returns a
    uint8 array the size of frame: 0 for pixels that stay lit, 1, 2, 3 ... for the cell that
    goes dark first, second, third. None if no cells are found (or OpenCV is missing).
    Cells touching the picture's edge (the background) are left alone."""
    import random as _random
    if cv2 is None:
        return None
    rng = rng or _random.Random()
    f = np.asarray(frame)
    h, w = f.shape[:2]
    k = min(1.0, max_side / max(h, w))
    small = cv2.resize(f, (max(1, int(w * k)), max(1, int(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else f
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    gx = cv2.Sobel(lab, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab, cv2.CV_32F, 0, 1, ksize=3)
    edge = np.sqrt((gx ** 2 + gy ** 2).sum(axis=2))
    flat = (edge < 40).astype(np.uint8)          # inside a cell: color changes only slowly
    flat = cv2.erode(flat, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=4)
    sh, sw = flat.shape
    min_area = sh * sw * 0.0008
    ground = ground_color(small)
    means = np.zeros((n, 3), np.float32)
    depth = cv2.distanceTransform(flat, cv2.DIST_L2, 3)   # how far inside its shape each pixel is
    deepest = np.zeros(n, np.float32)
    np.maximum.at(deepest, labels.ravel(), depth.ravel())
    ok = []
    solid = np.zeros(n, bool)   # real areas a fill must never enter: other cells, the background
    for i in range(1, n):
        x, y, cw, ch, area = stats[i]
        if x == 0 or y == 0 or x + cw >= sw or y + ch >= sh:
            solid[i] = True
            continue  # the background round the piece
        if area < min_area:
            continue  # specks on the lines: fine to cover
        if deepest[i] < 0.06 * max(cw, ch):
            continue  # thin and spread out: the lines themselves, not a cell
        solid[i] = True
        means[i] = small[labels == i].mean(axis=0)
        if np.abs(means[i] - ground).max() < 30:
            continue  # already the background color: filling it would change nothing
        ok.append(i)
    if not ok:
        return None
    # grow each cell out over its soft edge, right up to the line: an unclaimed pixel joins
    # the cell next to it if its color is nearer that cell's than the lines'
    lines = small[(labels == 0)]
    line = np.median(lines, axis=0).astype(np.float32) if len(lines) else ground
    keep = np.zeros(n, bool)
    keep[ok] = True
    grown = np.where(keep[labels], labels, 0).astype(np.uint16)
    px = small.astype(np.float32)
    # a fill may only ever reach onto lines and soft edges, never into another cell (one left
    # out because it's already the background's color, say)
    linelike = ~solid[labels]   # lines, their soft edges and specks on them
    for _ in range(8):
        near = cv2.dilate(grown, np.ones((3, 3), np.uint8))
        todo = (grown == 0) & (near > 0) & linelike
        if not todo.any():
            break
        c = px[todo]
        to_cell = np.abs(c - means[near[todo]]).sum(axis=1)
        to_line = np.abs(c - line).sum(axis=1)
        take = to_cell < to_line
        idx = np.nonzero(todo)
        grown[idx[0][take], idx[1][take]] = near[todo][take]
    # then spill a little onto the lines all round: the fill is the lines' color, so the
    # overlap can't be seen, and no light rim is left between a filled cell and its line
    reach = max(2, int(0.003 * max(sh, sw)))
    for _ in range(reach):  # one pixel at a time, so each line pixel goes to the nearest cell
        spill = cv2.dilate(grown, np.ones((3, 3), np.uint8))
        grown = np.where((grown == 0) & linelike, spill, grown)
    rng.shuffle(ok)
    pick = ok[:max(1, round(len(ok) * share))]
    ranks = np.zeros(n, np.uint8)
    for r, i in enumerate(pick[:255], 1):
        ranks[i] = r
    out = ranks[grown]
    if cores:
        # where a fill may never reach: the solid inside of every cell (filled or not, and the
        # background round the piece), a few pixels in from its edge. Everywhere else (the
        # lines, soft edges, specks) the shader lets a filled cell next to it darken it, so no
        # rim of the cell's old color can show
        inset = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
        lab = np.where(solid[labels] | (grown > 0), np.where(grown > 0, grown, labels.astype(np.uint16) + 30000), 0)
        lab = lab.astype(np.float32)
        same = (cv2.erode(lab, inset) == lab) & (cv2.dilate(lab, inset) == lab) & (lab > 0)
        core = same.astype(np.uint8)
    if k < 1:
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
        if cores:
            core = cv2.resize(core, (w, h), interpolation=cv2.INTER_NEAREST)
    return (out, core) if cores else out


def line_color(frame, ranks):
    """The color of a picture's grid lines: what is left once the cells (ranks from
    blackout_ranks with share 1, so every cell is marked) and anything the background color
    are taken away. None if nothing is left: the lines are the background's color."""
    f = np.asarray(frame)
    rest = (np.asarray(ranks) == 0) & (np.abs(f.astype(np.int16) - ground_color(f)).max(axis=2) > 30)
    if cv2 is not None:  # only the steady middles of the lines, not the soft rims round the cells
        gray = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        steady = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1)) < 24
        rest &= steady
    if rest.sum() < max(50, 0.002 * rest.size):
        return None  # lines the same color as the background (or none)
    return np.median(f[rest], axis=0).astype(np.float32)


def ground_color(frame):
    """The color round the edge of a picture: its background (white, black or other)."""
    f = np.asarray(frame)
    edge = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]]).reshape(-1, f.shape[2])
    return np.median(edge, axis=0).astype(np.float32)


class ArraySource:
    is_video = False

    def __init__(self, rgb):
        self.frame = np.ascontiguousarray(np.flipud(np.asarray(rgb, dtype=np.uint8)))
        self._changed = True

    @classmethod
    def from_frame(cls, frame):
        """Wrap an already flipped frame (e.g. from a preload cache) without copying."""
        src = cls.__new__(cls)
        src.frame, src._changed = frame, True
        return src

    @classmethod
    def solid(cls, rgb=(0, 0, 0), size=(2, 2)):
        return cls(np.full((size[1], size[0], 3), rgb, dtype=np.uint8))

    def update(self, dt, rate=1.0):
        changed, self._changed = self._changed, False
        return changed

    def close(self):
        pass


class ImageSource(ArraySource):
    def __init__(self, path, max_side=MAX_IMAGE_SIDE):
        # follow the file's rotation tag (phone photos and some editors store the picture turned and
        # say so in a tag), so pieces come up the way Finder and Preview show them
        img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        img.thumbnail((max_side, max_side), Image.LANCZOS)  # only ever shrinks
        super().__init__(np.asarray(img))


class ClipSource:
    """Loops a section of a video file. Playback speed follows `rate` (tempo stretch).

    Clips transcoded all keyframe (ffmpeg -g 1) seek exactly and loop cleanly.
    """
    is_video = True

    def __init__(self, path, start=0.0, end=None, max_side=1920):
        if cv2 is None:
            raise RuntimeError("opencv-python is needed for video clips")
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = n / self.fps if n > 0 else None
        self.start = max(0.0, float(start))
        self.end = float(end) if end is not None else duration
        if self.end is not None and self.end <= self.start:
            raise ValueError(f"clip end {self.end} is not after start {self.start}")
        self.max_side = max_side
        self.pos = self.start
        self._seek(self.start)
        if not self._read():
            raise RuntimeError(f"no frames at {self.start}s in {path}")
        self._changed = True

    def _seek(self, t):
        self.cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
        self._next_t = t  # source time of the next frame read() returns

    def _read(self):
        ok, bgr = self.cap.read()
        if not ok:
            return False
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(w, h) > self.max_side:
            k = self.max_side / max(w, h)
            rgb = cv2.resize(rgb, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        self.frame = np.ascontiguousarray(np.flipud(rgb))
        self._next_t += 1.0 / self.fps
        return True

    def _restart(self):
        self.pos = self.start
        self._seek(self.start)
        self._read()

    def update(self, dt, rate=1.0):
        changed, self._changed = self._changed, False
        self.pos += dt * rate
        if self.end is not None and self.pos >= self.end:
            length = self.end - self.start
            self.pos = self.start + (self.pos - self.end) % length
            self._seek(self.start)
            self._read()
            changed = True
        if self.pos - self._next_t > 0.5:  # far behind (high rate): jump instead of reading every frame
            self._seek(self.pos)
        while self._next_t <= self.pos + 1e-9:
            if not self._read():  # file ended before `end`
                self._restart()
                return True
            changed = True
        return changed

    def close(self):
        self.cap.release()


class ClipPool:
    """Opens video clips on a background thread ahead of time, so triggering one never
    stalls the picture while the file opens and the first frame decodes.

    prepare(key, factory) starts opening a clip; take(key, factory) hands over the ready one
    (or opens it right away if it wasn't prepared) and starts preparing a fresh copy, so the
    same note can be triggered again straight away.
    """

    def __init__(self, workers=2):
        from concurrent.futures import ThreadPoolExecutor
        self._ex = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="clip")
        self._ready = {}
        self._factories = {}

    def prepare(self, key, factory):
        self._discard(self._ready.pop(key, None))
        self._factories[key] = factory
        self._ready[key] = self._ex.submit(factory)

    def take(self, key, factory=None):
        factory = factory or self._factories.get(key)
        fut = self._ready.pop(key, None)
        src = fut.result() if fut is not None else factory()  # result() raises if opening failed
        self.prepare(key, factory)
        return src

    def clear(self):
        """Forget everything prepared (e.g. on a song change) and close the files."""
        for fut in self._ready.values():
            self._discard(fut)
        self._ready.clear()
        self._factories.clear()

    @staticmethod
    def _discard(fut):
        if fut is None:
            return

        def close(f):
            if not f.cancelled() and f.exception() is None:
                f.result().close()
        fut.add_done_callback(close)

    def shutdown(self):
        self.clear()
        self._ex.shutdown(wait=False, cancel_futures=True)
