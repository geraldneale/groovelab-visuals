"""Groovelab media: get pictures and clips from the server's store onto show machines.

    groove-stage FILE...        send new files to the server's staging area
    groove-review               look over staged files on the iMac: approve, rename, reject
    groove-sync [--clean]       before a gig: copy the approved library to this machine
    groove-media machine width=1280 height=720 fps=30
                                settings for this machine only (a slower laptop renders
                                smaller); "clear" removes them, nothing shows them
    groove-save [message]       on the iMac: put show changes (show.toml, eye markings,
                                never-again list) into GitHub for every machine
    groove-media status         what's on the server
    groove-media setup          make the server's folders and check it has ffmpeg
    groove-media seed FOLDER    put an existing library straight into approved (first move only)
    groove-media show-folder [PATH]   show or set where this machine keeps its show
    groove-update               get the newest code: from GitHub on a machine with git (then
                                it leaves a copy on the server), from the server otherwise

The full size files stay on the server until groove-sync copies them to a show machine.
Settings are in media.toml at the top of the repo.
"""
import hashlib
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


# ---------- the show, kept in GitHub ----------
#
# The show itself (show.toml), the eye markings (eyes.json) and the never-again list
# (never.json) live in the repo's show/ folder, so every machine gets them with
# groove-update like the code. The visuals read their working copy in this machine's show
# folder, next to the pictures; groove-update and groove-sync bring that copy up to date,
# and groove-save (on a machine with git) puts changes made there back into GitHub.

SHOW_FILES = ("show.toml", "eyes.json", "never.json")
APPLIED = ".show.toml.applied"   # in the show folder: which repo version was last put there


def read_json(path, default):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=0, sort_keys=True))
    tmp.replace(path)


def digest(path):
    try:
        return hashlib.sha1(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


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


def add_never(db, entries):
    if not entries:
        return
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE IF NOT EXISTS never (name TEXT PRIMARY KEY, since TEXT)")
    con.executemany("INSERT OR IGNORE INTO never (name, since) VALUES (?, ?)", entries.items())
    con.commit()
    con.close()


def apply_repo_show(st, repo=REPO, say=print):
    """Bring this machine's show folder up to date with the show in the repo."""
    src, dst = Path(repo) / "show", st.show
    if src.resolve() == dst.resolve():
        return 0
    parts = dst.parts
    if len(parts) > 2 and parts[1] == "Volumes" and not Path(*parts[:3]).is_dir():
        say("show folder's drive (%s) isn't plugged in; show not updated there" % Path(*parts[:3]))
        return 1
    try:
        dst.mkdir(parents=True, exist_ok=True)
        repo_h, local_h = digest(src / "show.toml"), digest(dst / "show.toml")
        applied_h = (dst / APPLIED).read_text().strip() if (dst / APPLIED).exists() else None
        if repo_h is None:
            pass
        elif repo_h == local_h:
            (dst / APPLIED).write_text(repo_h)
        elif local_h is None or local_h == applied_h:
            shutil.copy2(src / "show.toml", dst / "show.toml")
            (dst / APPLIED).write_text(repo_h)
            say("show.toml: updated to the version in GitHub")
        elif repo_h == applied_h or applied_h is None:
            # changed here since the last update, or a show that was here before GitHub had one
            say("show.toml: this machine's copy has changes not yet in GitHub (groove-save on the iMac shares them)")
        else:
            keep = dst / ("show.toml.before-update-" + time.strftime("%Y%m%d-%H%M%S"))
            shutil.copy2(dst / "show.toml", keep)
            shutil.copy2(src / "show.toml", dst / "show.toml")
            (dst / APPLIED).write_text(repo_h)
            say("show.toml: changed both here and in GitHub; took GitHub's, kept this machine's as %s" % keep.name)
        eyes = read_json(src / "eyes.json", {})
        local_eyes = read_json(dst / "eyes.json", {})
        merged = dict(eyes)
        merged.update(local_eyes)          # markings made here and not yet saved stay
        if merged != local_eyes:
            write_json(dst / "eyes.json", merged)
        add_never(dst / "shuffle.db", {k: v for k, v in read_json(src / "never.json", {}).items()
                                       if k not in read_never(dst / "shuffle.db")})
    except (OSError, sqlite3.Error) as e:
        say("couldn't update the show in %s (%s)." % (dst, e.strerror if isinstance(e, OSError) else e))
        if str(dst).startswith("/Volumes/"):
            say("On a Mac this is usually Terminal lacking permission for the drive: System Settings >"
                " Privacy & Security > Files & Folders > Terminal > Removable Volumes.")
        return 1
    return 0


def cmd_save(st, message, repo=REPO, say=print):
    """Put this machine's show changes into GitHub (and the server copy for show machines)."""
    if not has_git(repo):
        say("Saving to GitHub needs a machine with git (the iMac). Changes made here stay on this"
            " machine until then; describe them to Claude, or make them on the iMac.")
        return 1
    src, dst = st.show, Path(repo) / "show"
    try:
        if src.resolve() != dst.resolve():
            if (src / "show.toml").exists():
                shutil.copy2(src / "show.toml", dst / "show.toml")
        eyes = read_json(dst / "eyes.json", {})
        eyes.update(read_json(src / "eyes.json", {}))
        write_json(dst / "eyes.json", eyes)
        never = read_json(dst / "never.json", {})
        never.update(read_never(src / "shuffle.db"))
        write_json(dst / "never.json", never)
    except OSError as e:
        say("couldn't read the show in %s (%s)." % (src, e.strerror))
        return 1
    git = ["git", "-C", str(repo)]
    subprocess.run(git + ["add", "--"] + ["show/" + f for f in SHOW_FILES])
    if subprocess.run(git + ["diff", "--cached", "--quiet"]).returncode == 0:
        say("Nothing new to save; GitHub already has this show.")
        return 0
    who = ["-c", "user.name=Gerald Neale", "-c", "user.email=53587595+geraldneale@users.noreply.github.com"]
    msg = message or "Show settings from %s" % os.uname()[1]
    if subprocess.run(["git"] + who + ["-C", str(repo), "commit", "-q", "-m", msg]).returncode != 0:
        return 1
    if subprocess.run(git + ["pull", "-q", "--rebase"]).returncode != 0:
        subprocess.run(git + ["rebase", "--abort"], capture_output=True)
        say("GitHub has other changes to the show that clash with these. Saved here only; ask Claude to sort it out.")
        return 1
    if subprocess.run(git + ["push", "-q"]).returncode != 0:
        say("Saved here but couldn't send to GitHub (internet?). Run groove-save again later.")
        return 1
    if (src / "show.toml").exists():
        (src / APPLIED).write_text(digest(dst / "show.toml") or "")
    publish_code(st, repo)
    say("Saved to GitHub: %s. Other machines get it with groove-update." % msg)
    return 0


def cmd_sync(st, clean=False):
    """Copy the approved library into this machine's show folder, only what changed."""
    check_show_folder(st)
    apply_repo_show(st)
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


# ---------- this machine's own render settings ----------

MACHINE_KEYS = ("width", "height", "fps", "display", "fullscreen", "preview_width", "offset_ms")


def machine_file():
    return show_setting_file().parent / "machine.toml"


def cmd_machine(args):
    """groove-media machine width=1280 height=720 fps=30 | clear | (nothing: show them)."""
    f = machine_file()
    if args == ["clear"]:
        if f.exists():
            f.unlink()
        print("this machine now uses the show's own settings")
        return 0
    current = {}
    if f.exists():
        for line in f.read_text().splitlines():
            m = re.match(r"\s*(\w+)\s*=\s*(\S+)", line)
            if m:
                current[m.group(1)] = m.group(2)
    for a in args:
        if "=" not in a:
            raise SystemExit("write settings as name=value, e.g. groove-media machine width=1280 height=720 fps=30")
        k, v = a.split("=", 1)
        if k not in MACHINE_KEYS:
            raise SystemExit("%s isn't a machine setting; these are: %s" % (k, ", ".join(MACHINE_KEYS)))
        v = v.strip().lower()
        if k == "fullscreen":
            if v not in ("true", "false"):
                raise SystemExit("fullscreen is true or false")
        elif not re.match(r"-?\d+$", v):
            raise SystemExit("%s must be a whole number" % k)
        current[k] = v
    if args:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("# this machine only (groove-media machine); wins over show.toml\n[output]\n" +
                     "".join("%s = %s\n" % kv for kv in sorted(current.items())))
    if current:
        print("this machine's own settings: " + ", ".join("%s = %s" % kv for kv in sorted(current.items())))
    else:
        print("no machine settings; this machine uses the show's own")
    return 0


# ---------- code updates ----------

# The show's own files (show.toml, eyes.json, never.json) go along with the code; what each
# machine keeps for itself in the repo's show/ folder does not.
CODE_EXCLUDES = ["/.git/", "__pycache__/", ".DS_Store", "/show/art/", "/show/clips/",
                 "/show/removed/", "/show/shuffle.db", "/show/.show.toml.applied"]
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
    apply_repo_show(st, repo)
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
        if cmd == "machine":
            return cmd_machine(rest)
        if cmd == "save":
            return cmd_save(st, " ".join(rest))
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
