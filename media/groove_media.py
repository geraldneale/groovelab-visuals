"""Groovelab media: get pictures and clips from the server's store onto show machines.

    groove-stage FILE...        send new files to the server's staging area
    groove-review               look over staged files on the iMac: approve, rename, reject
    groove-sync [--clean]       before a gig: copy the approved library to this machine, and
                                bring the show settings in step with the other machines
    groove-media settings       only the show settings step
    groove-media status         what's on the server
    groove-media setup          make the server's folders and check it has ffmpeg
    groove-media seed FOLDER    put an existing library straight into approved (first move only)
    groove-media show-folder [PATH]   show or set where this machine keeps its show
    groove-update               get the newest code: from GitHub on a machine with git (then
                                it leaves a copy on the server), from the server otherwise

The full size files stay on the server until groove-sync copies them to a show machine.
Settings are in media.toml at the top of the repo.
"""
import io
import json
import os
import re
import shlex
import shutil
import sqlite3
import subprocess
import time
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
SERVER_SCRIPT = HERE / "groove_server.py"

sys.path.insert(0, str(HERE))
from groove_server import kind_of  # noqa: E402  (same file the server runs)


# ---------- settings ----------

def read_toml(path):
    """media.toml is flat [section] key = "value"; read it without needing tomli."""
    out, section = {}, None
    for raw in Path(path).read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"\[([^\]]+)\]$", line)
        if m:
            section = out.setdefault(m.group(1).strip(), {})
            continue
        m = re.match(r'([A-Za-z_][\w-]*)\s*=\s*"([^"]*)"', line)
        if m and section is not None:
            section[m.group(1)] = m.group(2)
    return out


class Settings:
    def __init__(self, path=None):
        path = Path(path or os.environ.get("GROOVE_MEDIA_TOML", REPO / "media.toml"))
        t = read_toml(path) if path.exists() else {}
        srv, loc = t.get("server", {}), t.get("local", {})
        self.host = os.environ.get("GROOVE_HOST", srv.get("host", ""))
        self.root = os.environ.get("GROOVE_ROOT", srv.get("root", "~/groovelab-media"))
        saved = saved_show()
        show = os.path.expanduser(os.environ.get("GROOVE_SHOW") or saved or loc.get("show", "show"))
        self.show = (path.parent / show).resolve() if not os.path.isabs(show) else Path(show)
        if not self.host:
            raise SystemExit("No server set: put host = \"user@address\" under [server] in media.toml")

    @property
    def local(self):
        """host = "local" keeps the store in a folder on this machine (for tests and trying it out)."""
        return self.host == "local"


def show_setting_file():
    return Path(os.environ.get("GROOVE_CONFIG", "~/.config/groovelab-visuals")).expanduser() / "show-folder"


def saved_show():
    """This machine's show folder, as set with groove-media show-folder."""
    try:
        return show_setting_file().read_text().strip() or None
    except OSError:
        return None


def cmd_show_folder(st, path):
    if not path:
        print("show folder: %s" % st.show)
        print("change it with: groove-media show-folder /path/to/folder")
        return 0
    p = Path(os.path.expanduser(path)).resolve()
    if str(p).startswith("/Volumes/") and not Path(*p.parts[:3]).is_dir():
        raise SystemExit("%s is not plugged in" % Path(*p.parts[:3]))
    p.mkdir(parents=True, exist_ok=True)
    f = show_setting_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(str(p) + "\n")
    print("show folder on this machine is now %s" % p)
    return 0


def check_show_folder(st):
    """Stop if the show folder is on a drive that isn't plugged in."""
    parts = st.show.parts
    if len(parts) > 2 and parts[1] == "Volumes" and not Path(*parts[:3]).is_dir():
        raise SystemExit("The show folder is on %s, which isn't plugged in." % Path(*parts[:3]))


SSH_OPTS = ["-o", "ControlMaster=auto", "-o", "ControlPath=~/.ssh/cm-groove-%C",
            "-o", "ControlPersist=120", "-o", "ServerAliveInterval=15"]


def remote(st, *args, binary=False):
    """Run a groove_server.py command on the server and return its output."""
    if st.local:
        cmd = [sys.executable, str(SERVER_SCRIPT)] + list(args)
        env = dict(os.environ, GROOVE_ROOT=st.root)
        r = subprocess.run(cmd, capture_output=True, env=env)
    else:
        line = "GROOVE_ROOT=%s python3 - %s" % (shlex.quote(st.root), " ".join(shlex.quote(a) for a in args))
        with open(SERVER_SCRIPT, "rb") as script:
            r = subprocess.run(["ssh"] + SSH_OPTS + [st.host, line], stdin=script, capture_output=True)
    if binary:
        if r.returncode != 0:
            raise SystemExit("server: " + r.stderr.decode(errors="replace").strip())
        return r.stdout
    text = r.stdout.decode(errors="replace").strip()
    try:
        res = json.loads(text.splitlines()[-1]) if text else {}
    except ValueError:
        res = {}
    if r.returncode != 0 or "error" in res or not text:
        msg = res.get("error") or r.stderr.decode(errors="replace").strip() or text or "no answer"
        raise RuntimeError(msg)
    return res


def server_path(st, sub):
    """Path to a server folder in the form rsync takes."""
    if st.local:
        return os.path.join(os.path.expanduser(st.root), sub)
    return "%s:%s/%s" % (st.host, st.root.rstrip("/"), sub)


def rsync(st, args):
    if not shutil.which("rsync"):
        raise SystemExit("rsync is missing (Ubuntu: sudo apt install rsync; Macs have it)")
    cmd = ["rsync", "-rt", "--partial"]
    if not st.local:
        cmd += ["-e", "ssh " + " ".join(SSH_OPTS)]
    return subprocess.run(cmd + args).returncode


# ---------- names ----------

def tidy_name(name):
    """A plain file name: lower case, underscores for spaces, no odd characters."""
    stem, ext = os.path.splitext(name.strip())
    stem = re.sub(r"\s+", "_", stem.lower())
    stem = re.sub(r"[^a-z0-9_.+-]", "", stem).strip("._-")
    return (stem or "untitled") + ext.lower()


def with_ext(new, old):
    """Keep the original extension if a new name doesn't give one."""
    if os.path.splitext(new)[1].lower() == os.path.splitext(old)[1].lower():
        return new
    return new + os.path.splitext(old)[1].lower()


# ---------- commands ----------

def cmd_stage(st, files):
    if not files:
        raise SystemExit("usage: groove-stage FILE... (pictures or videos to send for review)")
    send = []
    for f in files:
        p = Path(f)
        if not p.is_file():
            print("skipped, not a file: %s" % f)
        elif kind_of(p.name) is None:
            print("skipped, not a picture or video: %s" % f)
        else:
            send.append(str(p))
    if not send:
        return 1
    remote(st, "setup")
    rc = rsync(st, ["-v"] + send + [server_path(st, "staging/")])
    if rc == 0:
        print("%d sent for review. Look them over on the iMac with groove-review." % len(send))
    return rc


def cmd_status(st):
    s = remote(st, "status")
    print("server folder:  %s" % s["root"])
    print("waiting review: %d" % s["staging"])
    print("library:        %d pictures, %d clips" % (s["art"], s["clips"]))
    print("rejected:       %d (emptied after 30 days)" % s["rejected"])
    print("free space:     %s GB" % s["free_gb"])
    if not s["ffmpeg"]:
        print("ffmpeg is not on the server, so previews can't be made: sudo apt install ffmpeg")
    return 0


def cmd_setup(st):
    s = remote(st, "setup")
    print("server folders ready in %s" % s["root"])
    if not s["ffmpeg"]:
        print("Now install ffmpeg on the server for previews:  ssh %s sudo apt install -y ffmpeg" % st.host)
    return 0


def cmd_seed(st, folder):
    """First move: an existing library goes straight into approved, skipping review."""
    if not folder or not Path(folder).is_dir():
        raise SystemExit("usage: groove-media seed FOLDER  (a folder holding art/ and clips/, or loose files)")
    folder = Path(folder)
    remote(st, "setup")
    rc = 0
    for kind in ("art", "clips"):
        src = folder / kind if (folder / kind).is_dir() else folder
        files = sorted(str(p) for p in src.iterdir() if p.is_file() and kind_of(p.name) == kind)
        if not files:
            continue
        print("%s: %d files" % (kind, len(files)))
        for i in range(0, len(files), 200):
            rc |= rsync(st, ["--ignore-existing"] + files[i:i + 200] + [server_path(st, "approved/%s/" % kind)])
    print("done. groove-media status shows the library.")
    return rc


# ---------- shared show settings ----------
#
# show.toml, the eye markings (eyes.json) and the never-again list travel through the
# server's settings/ folder, so a change made at the projector reaches the iMac and back.
# show.toml: the newer copy wins; a copy that loses is kept beside it. Eye markings: both
# machines' markings are kept, the newer file winning where they differ. Never-again: both
# lists together.

def read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=0))
    tmp.replace(path)


def mtime(path):
    try:
        return Path(path).stat().st_mtime
    except OSError:
        return None


def sync_show_toml(local, shared, say):
    lt, st_ = mtime(local), mtime(shared)
    if lt is None and st_ is None:
        return
    if st_ is None:
        shutil.copy2(local, shared)
        say("show.toml: sent this machine's copy (the first one shared)")
    elif lt is None:
        shutil.copy2(shared, local)
        say("show.toml: took the shared copy")
    elif Path(local).read_bytes() == Path(shared).read_bytes():
        say("show.toml: same everywhere")
    elif lt > st_:
        shutil.copy2(local, shared)
        say("show.toml: this machine's is newer, sent it")
    else:
        keep = Path(local).with_name("show.toml.before-sync-" + time.strftime("%Y%m%d-%H%M%S"))
        shutil.copy2(local, keep)
        shutil.copy2(shared, local)
        say("show.toml: took the newer shared copy (this machine's old one kept as %s)" % keep.name)


def merge_newer_wins(a, a_time, b, b_time):
    """Everything from both; where they differ, the newer file's entry."""
    old, new = (a, b) if (a_time or 0) <= (b_time or 0) else (b, a)
    merged = dict(old)
    merged.update(new)
    return merged


def sync_eyes(local, shared, say):
    if mtime(local) is None and mtime(shared) is None:
        return
    lo, sh = read_json(local, {}), read_json(shared, {})
    merged = merge_newer_wins(lo, mtime(local), sh, mtime(shared))
    if merged != lo:
        write_json(local, merged)
    if merged != sh:
        write_json(shared, merged)
    missing = object()
    changed = sum(1 for k, v in merged.items() if lo.get(k, missing) != v)
    if changed:
        say("eye markings: %d new or changed here (%d pictures in all)" % (changed, len(merged)))


def read_never(db):
    if not Path(db).exists():
        return {}
    con = sqlite3.connect(str(db))
    try:
        return dict(con.execute("SELECT name, since FROM never").fetchall())
    except sqlite3.Error:
        return {}
    finally:
        con.close()


def sync_never(db, shared, say):
    lo, sh = read_never(db), read_json(shared, {})
    if not lo and not sh:
        return
    merged = dict(sh)
    merged.update(lo)
    new_here = {k: v for k, v in merged.items() if k not in lo}
    if new_here:
        con = sqlite3.connect(str(db))
        con.execute("CREATE TABLE IF NOT EXISTS never (name TEXT PRIMARY KEY, since TEXT)")
        con.executemany("INSERT OR IGNORE INTO never (name, since) VALUES (?, ?)", new_here.items())
        con.commit()
        con.close()
    if merged != sh:
        write_json(shared, merged)
    if new_here or merged != sh:
        say("never again: %d pieces (%d new here)" % (len(merged), len(new_here)))


def sync_settings(st, say=print):
    """Bring show.toml, eye markings and the never-again list in step through the server."""
    check_show_folder(st)
    st.show.mkdir(parents=True, exist_ok=True)
    remote(st, "setup")
    with tempfile.TemporaryDirectory(prefix="groove-settings-") as tmp:
        rc = rsync(st, [server_path(st, "settings/"), tmp + "/"])
        if rc != 0:
            say("couldn't fetch the shared settings; left this machine's as they are")
            return rc
        try:
            sync_show_toml(st.show / "show.toml", Path(tmp) / "show.toml", say)
            sync_eyes(st.show / "eyes.json", Path(tmp) / "eyes.json", say)
            sync_never(st.show / "shuffle.db", Path(tmp) / "never.json", say)
        except (OSError, sqlite3.Error) as e:
            say("couldn't read or write the show settings in %s (%s)." % (st.show, e.strerror if isinstance(e, OSError) else e))
            if str(st.show).startswith("/Volumes/"):
                say("On a Mac this is usually Terminal lacking permission for the drive: System Settings >"
                    " Privacy & Security > Files and Folders > Terminal > Removable Volumes.")
            say("Settings left as they were; nothing was sent.")
            return 1
        return rsync(st, [tmp + "/", server_path(st, "settings/")])


def cmd_sync(st, clean=False):
    """Copy the approved library into this machine's show folder, only what changed."""
    check_show_folder(st)
    sync_settings(st)
    m = remote(st, "manifest")
    total = len(m["art"]) + len(m["clips"])
    if total == 0:
        print("The library on the server is empty; nothing to copy. (groove-media seed puts one there.)")
        return 1
    print("Copying the library to %s" % st.show)
    rc = 0
    for kind in ("art", "clips"):
        dst = st.show / kind
        dst.mkdir(parents=True, exist_ok=True)
        rc |= rsync(st, [server_path(st, "approved/%s/" % kind), str(dst) + "/"])
    extra = extras(st.show, m)
    if extra and clean:
        removed = st.show / "removed"
        removed.mkdir(exist_ok=True)
        for p in extra:
            shutil.move(str(p), str(removed / p.name))
        print("%d files no longer in the library moved to %s" % (len(extra), removed))
    elif extra:
        print("%d files here are not in the library (rejected or renamed since):" % len(extra))
        for p in extra[:10]:
            print("   " + str(p.relative_to(st.show)))
        if len(extra) > 10:
            print("   ...")
        print("groove-sync --clean moves them aside so they stop showing.")
    if rc == 0:
        print("Up to date: %d pictures, %d clips." % (len(m["art"]), len(m["clips"])))
    return rc


def extras(show, manifest):
    out = []
    for kind in ("art", "clips"):
        d = show / kind
        if d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and not p.name.startswith(".") and p.name not in manifest[kind]:
                    out.append(p)
    return out


# ---------- code updates ----------

CODE_EXCLUDES = ["/.git/", "__pycache__/", "/show/", ".DS_Store"]
VERSION_FILE = "VERSION.txt"


def has_git(repo=REPO):
    """git that really works here (on a Mac without developer tools /usr/bin/git is a stub)."""
    if not shutil.which("git") or not (Path(repo) / ".git").is_dir():
        return False
    if sys.platform == "darwin":
        if subprocess.run(["xcode-select", "-p"], capture_output=True).returncode != 0:
            return False
    return True


def code_version(repo=REPO):
    """What version this copy of the code is, in a line a person can read."""
    if has_git(repo):
        r = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%h %cd %s",
                            "--date=format:%Y-%m-%d %H:%M"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    try:
        return (Path(repo) / VERSION_FILE).read_text().strip()
    except OSError:
        return "unknown"


def excludes():
    out = []
    for e in CODE_EXCLUDES:
        out += ["--exclude", e]
    return out


def publish_code(st, repo=REPO):
    """Leave a copy of this code on the server for show machines without git."""
    (Path(repo) / VERSION_FILE).write_text(code_version(repo) + "\n")
    remote(st, "setup")
    return rsync(st, ["--delete"] + excludes() + [str(repo) + "/", server_path(st, "code/")])


def fetch_code(st, repo=REPO):
    """Replace this copy of the code with the one on the server."""
    s = remote(st, "status")
    if not s.get("code"):
        raise SystemExit("There's no code on the server yet. Run groove-update on the iMac first.")
    return rsync(st, ["--delete"] + excludes() + [server_path(st, "code/"), str(repo) + "/"])


def run_install(repo=REPO):
    return subprocess.run(["sh", str(Path(repo) / "install.sh")], cwd=str(repo)).returncode


def cmd_update(st, repo=REPO):
    before = code_version(repo)
    if has_git(repo):
        print("Getting the newest code from GitHub")
        rc = subprocess.run(["git", "-C", str(repo), "pull", "--ff-only"]).returncode
        if rc != 0:
            return rc
        rc = run_install(repo)
        if rc != 0:
            return rc
        if publish_code(st, repo) == 0:
            print("Left a copy on the server for the show machines (groove-update there gets it).")
        else:
            print("Couldn't leave a copy on the server; the show machines won't see this version yet.")
    else:
        print("Getting the newest code from the server")
        rc = fetch_code(st, repo)
        if rc != 0:
            return rc
        rc = run_install(repo)
        if rc != 0:
            return rc
    after = code_version(repo)
    print("version: %s%s" % (after, "  (no change)" if after == before else ""))
    return 0


def fetch_pack(st, into):
    """Previews and the list of staged files, unpacked into a temp folder."""
    data = remote(st, "pack", binary=True)
    tmp = Path(into)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as tar:
        for member in tar:
            if member.isfile() and not member.name.startswith("/") and ".." not in member.name:
                if hasattr(tarfile, "data_filter"):
                    tar.extract(member, tmp, filter="data")
                else:
                    tar.extract(member, tmp)
    return json.loads((tmp / "list.json").read_text())


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    st = Settings()
    cmd, rest = argv[0], argv[1:]
    try:
        if cmd == "stage":
            return cmd_stage(st, rest)
        if cmd == "sync":
            return cmd_sync(st, clean="--clean" in rest)
        if cmd == "status":
            return cmd_status(st)
        if cmd == "setup":
            return cmd_setup(st)
        if cmd == "seed":
            return cmd_seed(st, rest[0] if rest else None)
        if cmd == "update":
            return cmd_update(st)
        if cmd == "version":
            print(code_version())
            return 0
        if cmd == "publish-code":
            rc = publish_code(st)
            if rc == 0:
                print("Copy of this code (%s) left on the server for the show machines." % code_version())
            return rc
        if cmd == "settings":
            return sync_settings(st)
        if cmd == "showpath":
            check_show_folder(st)
            print(st.show)
            return 0
        if cmd == "show-folder":
            return cmd_show_folder(st, rest[0] if rest else None)
        if cmd == "review":
            from groove_review import review
            with tempfile.TemporaryDirectory(prefix="groove-review-") as tmp:
                return review(st, tmp)
    except RuntimeError as e:
        print("server said: %s" % e, file=sys.stderr)
        return 1
    print("unknown command: %s\n" % cmd)
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
