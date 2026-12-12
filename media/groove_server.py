"""Server half of the media store. Runs on the droplet, sent over ssh each time:

    ssh HOST python3 - COMMAND ARGS... < groove_server.py

so nothing needs installing on the server but ffmpeg (sudo apt install ffmpeg).
Uses only the Python standard library, Python 3.8 or newer.

Folders under the media root (default ~/groovelab-media):
    staging/    new files land here, any name, subfolders fine
    approved/   the show library: art/ for pictures, clips/ for video
    rejected/   rejected files, by date; emptied after 30 days
    thumbs/     small previews made here for the review tool
    settings/   the shared show settings: show.toml, eyes.json (eye markings) and
                never.json (pieces dropped for good), kept in step by groove-sync
    code/       a copy of the code as last updated on a machine with git, for
                show machines without git (groove-update fetches it)

Commands (results as JSON on stdout, except "pack" which writes a tar):
    setup                    make the folders, check ffmpeg
    pack                     a tar of list.json plus a preview of every staged file
    approve REL NAME         staging/REL -> approved/<art|clips>/NAME
    reject REL               staging/REL -> rejected/<date>/REL
    move FROM TO             undo: move a file back (both inside the root)
    manifest                 every approved file with its size
    status                   counts and free disk space
"""
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
KEEP_REJECTED_DAYS = 30
THUMB_SIDE = 720


def kind_of(name):
    ext = os.path.splitext(name)[1].lower()
    if ext in IMAGE_EXT:
        return "art"
    if ext in VIDEO_EXT:
        return "clips"
    return None


def root_dir():
    return os.path.abspath(os.path.expanduser(os.environ.get("GROOVE_ROOT", "~/groovelab-media")))


def setup(root):
    for sub in ("staging", "approved/art", "approved/clips", "rejected", "thumbs", "code", "settings"):
        os.makedirs(os.path.join(root, sub), exist_ok=True)
    return {"root": root, "ffmpeg": bool(shutil.which("ffmpeg")), "ffprobe": bool(shutil.which("ffprobe"))}


def inside(root, rel):
    """Full path for rel, refusing anything that climbs out of root."""
    root = os.path.abspath(root)
    full = os.path.abspath(os.path.join(root, rel))
    if full != root and not full.startswith(root + os.sep):
        raise ValueError("path outside the media folder: " + rel)
    return full


def staged(root):
    out = []
    base = os.path.join(root, "staging")
    for dirpath, dirnames, files in os.walk(base):
        dirnames[:] = sorted((d for d in dirnames if not d.startswith(".")), key=str.lower)
        for f in sorted(files, key=str.lower):
            if f.startswith("."):
                continue
            full = os.path.join(dirpath, f)
            rel = os.path.relpath(full, base)
            st = os.stat(full)
            out.append({"rel": rel, "size": st.st_size, "mtime": int(st.st_mtime), "kind": kind_of(f)})
    return out


def probe(path):
    """Width, height and seconds (0 for a still) from ffprobe, or {} if it can't tell."""
    if not shutil.which("ffprobe"):
        return {}
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
                            "-show_entries", "stream=width,height:format=duration",
                            "-of", "json", path], capture_output=True, text=True, timeout=60)
        j = json.loads(r.stdout or "{}")
        s = (j.get("streams") or [{}])[0]
        dur = float((j.get("format") or {}).get("duration") or 0)
        return {"w": s.get("width"), "h": s.get("height"), "seconds": round(dur, 1)}
    except (ValueError, subprocess.SubprocessError, OSError):
        return {}


def thumb_key(item):
    raw = "%s|%d|%d" % (item["rel"], item["size"], item["mtime"])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def make_thumb(src, dst, kind, seconds):
    """A preview JPEG: the picture, or four frames of a clip in a 2x2 grid."""
    if not shutil.which("ffmpeg"):
        return False
    scale = "scale='min(%d,iw)':-2" % THUMB_SIDE
    if kind == "clips" and seconds and seconds > 1:
        half = THUMB_SIDE // 2
        vf = "fps=%f,scale=%d:-2,tile=2x2" % (4.0 / seconds, half)
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", vf, "-frames:v", "1", "-q:v", "4", dst]
    else:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", scale, "-frames:v", "1", "-q:v", "4", dst]
    try:
        subprocess.run(cmd, capture_output=True, timeout=180)
    except (subprocess.SubprocessError, OSError):
        return False
    return os.path.exists(dst) and os.path.getsize(dst) > 0


def purge_rejected(root, days=KEEP_REJECTED_DAYS):
    base = os.path.join(root, "rejected")
    cutoff = time.time() - days * 86400
    gone = 0
    if not os.path.isdir(base):
        return 0
    for d in os.listdir(base):
        full = os.path.join(base, d)
        if os.path.isdir(full) and os.path.getmtime(full) < cutoff:
            shutil.rmtree(full, ignore_errors=True)
            gone += 1
    return gone


def pack(root, out):
    """Tar of list.json and thumbs/<key>.jpg for every staged file, to the review tool."""
    setup(root)
    purge_rejected(root)
    items = staged(root)
    thumbs = os.path.join(root, "thumbs")
    info_path = os.path.join(thumbs, "info.json")
    try:
        with open(info_path) as f:
            info = json.load(f)
    except (OSError, ValueError):
        info = {}
    keep = set()
    for it in items:
        key = thumb_key(it)
        keep.add(key)
        if key not in info:
            info[key] = probe(os.path.join(root, "staging", it["rel"]))
        it.update(info[key])
        it["thumb"] = key + ".jpg"
        tp = os.path.join(thumbs, it["thumb"])
        if it["kind"] and not os.path.exists(tp):
            make_thumb(os.path.join(root, "staging", it["rel"]), tp, it["kind"], it.get("seconds"))
        if not os.path.exists(tp):
            it["thumb"] = None
    for f in os.listdir(thumbs):  # drop previews of files no longer staged
        if f.endswith(".jpg") and f[:-4] not in keep:
            os.remove(os.path.join(thumbs, f))
    info = {k: v for k, v in info.items() if k in keep}
    with open(info_path, "w") as f:
        json.dump(info, f)
    with tarfile.open(fileobj=out, mode="w|") as tar:
        data = json.dumps(items).encode("utf-8")
        ti = tarfile.TarInfo("list.json")
        ti.size = len(data)
        tar.addfile(ti, io.BytesIO(data))
        for it in items:
            if it["thumb"]:
                tar.add(os.path.join(thumbs, it["thumb"]), arcname="thumbs/" + it["thumb"])


def safe_name(name):
    name = name.strip()
    if not name or "/" in name or "\\" in name or name.startswith(".") or name in ("..",):
        raise ValueError("not a usable file name: %r" % name)
    return name


def approve(root, rel, name):
    src = inside(os.path.join(root, "staging"), rel)
    if not os.path.isfile(src):
        raise ValueError("not in staging: " + rel)
    name = safe_name(name)
    if not os.path.splitext(name)[1]:
        name += os.path.splitext(rel)[1].lower()
    kind = kind_of(name)
    if kind is None:
        raise ValueError("not a picture or video: " + name)
    dst_rel = os.path.join("approved", kind, name)
    dst = inside(root, dst_rel)
    if os.path.exists(dst):
        raise ValueError("already in the library: " + dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    prune_empty(os.path.join(root, "staging"), os.path.dirname(src))
    return {"from": os.path.join("staging", rel), "to": dst_rel}


def reject(root, rel):
    src = inside(os.path.join(root, "staging"), rel)
    if not os.path.isfile(src):
        raise ValueError("not in staging: " + rel)
    dst_rel = os.path.join("rejected", time.strftime("%Y-%m-%d"), rel)
    dst = inside(root, dst_rel)
    stem, ext = os.path.splitext(dst)
    n = 2
    while os.path.exists(dst):
        dst = "%s-%d%s" % (stem, n, ext)
        n += 1
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    prune_empty(os.path.join(root, "staging"), os.path.dirname(src))
    return {"from": os.path.join("staging", rel), "to": os.path.relpath(dst, root)}


def move(root, frm, to):
    src, dst = inside(root, frm), inside(root, to)
    if not os.path.isfile(src):
        raise ValueError("not found: " + frm)
    if os.path.exists(dst):
        raise ValueError("already there: " + to)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.move(src, dst)
    return {"from": frm, "to": to}


def prune_empty(stop, d):
    """Remove folders emptied by a move, up to but not including stop."""
    stop = os.path.abspath(stop)
    d = os.path.abspath(d)
    while d != stop and d.startswith(stop + os.sep):
        try:
            os.rmdir(d)
        except OSError:
            return
        d = os.path.dirname(d)


def manifest(root):
    out = {}
    for kind in ("art", "clips"):
        base = os.path.join(root, "approved", kind)
        out[kind] = {}
        if os.path.isdir(base):
            for f in sorted(os.listdir(base)):
                full = os.path.join(base, f)
                if os.path.isfile(full) and not f.startswith("."):
                    out[kind][f] = os.path.getsize(full)
    return out


def status(root):
    setup(root)
    m = manifest(root)
    rej = 0
    for _, _, files in os.walk(os.path.join(root, "rejected")):
        rej += len(files)
    du = shutil.disk_usage(root)
    return {"root": root, "staging": len(staged(root)), "art": len(m["art"]), "clips": len(m["clips"]),
            "rejected": rej, "free_gb": round(du.free / 1e9, 1),
            "code": os.path.isfile(os.path.join(root, "code", "install.sh")),
            "ffmpeg": bool(shutil.which("ffmpeg"))}


def main(argv):
    root = root_dir()
    if not argv:
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    try:
        if cmd == "pack":
            pack(root, sys.stdout.buffer)
            return 0
        if cmd == "setup":
            res = setup(root)
        elif cmd == "approve":
            res = approve(root, args[0], args[1])
        elif cmd == "reject":
            res = reject(root, args[0])
        elif cmd == "move":
            res = move(root, args[0], args[1])
        elif cmd == "manifest":
            res = manifest(root)
        elif cmd == "status":
            res = status(root)
        else:
            raise ValueError("unknown command: " + cmd)
    except (ValueError, IndexError, OSError) as e:
        print(json.dumps({"error": str(e)}))
        return 1
    print(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
