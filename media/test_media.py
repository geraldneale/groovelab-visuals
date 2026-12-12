"""Tests for the media store, run against a folder on this machine (host = "local"):
    python3 -m unittest test_media
Needs nothing but Python; the preview test needs ffmpeg and the copy tests need rsync,
and they are skipped without them."""
import io
import json
import os
import shutil
import sqlite3
import subprocess
import time
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import groove_server as gs  # noqa: E402
import groove_media as gm  # noqa: E402

FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
RSYNC = bool(shutil.which("rsync"))


def make_picture(path, color="red"):
    if FFMPEG:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=%s:s=320x200" % color,
                        "-frames:v", "1", str(path)], check=True)
    else:
        Path(path).write_bytes(b"not really a picture")


def make_clip(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=320x240:d=3:r=10",
                    "-pix_fmt", "yuv420p", str(path)], check=True)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = str(self.tmp / "store")
        self.show = self.tmp / "show"
        toml = self.tmp / "media.toml"
        toml.write_text('[server]\nhost = "local"   # test\nroot = "%s"\n\n[local]\nshow = "show"\n' % self.root)
        os.environ["GROOVE_MEDIA_TOML"] = str(toml)
        for k in ("GROOVE_HOST", "GROOVE_ROOT", "GROOVE_SHOW"):
            os.environ.pop(k, None)
        os.environ["GROOVE_CONFIG"] = str(self.tmp / "config")
        self.st = gm.Settings()
        gs.setup(self.root)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)
        os.environ.pop("GROOVE_MEDIA_TOML", None)
        os.environ.pop("GROOVE_CONFIG", None)

    def stage(self, rel, color="red"):
        p = Path(self.root, "staging", rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        make_picture(p, color)
        return p


class TestSettings(Base):
    def test_reads_media_toml(self):
        self.assertTrue(self.st.local)
        self.assertEqual(self.st.root, self.root)
        self.assertEqual(self.st.show, (self.tmp / "show").resolve())

    def test_repo_media_toml_parses(self):
        t = gm.read_toml(HERE.parent / "media.toml")
        self.assertIn("@", t["server"]["host"])
        self.assertEqual(t["local"]["show"], "show")

    def test_env_overrides(self):
        os.environ["GROOVE_SHOW"] = str(self.tmp / "elsewhere")
        try:
            self.assertEqual(gm.Settings().show, self.tmp / "elsewhere")
        finally:
            del os.environ["GROOVE_SHOW"]


    def test_saved_show_folder(self):
        target = self.tmp / "drive" / "show"
        gm.cmd_show_folder(self.st, str(target))
        self.assertTrue(target.is_dir())
        self.assertEqual(gm.Settings().show, target.resolve())
        os.environ["GROOVE_SHOW"] = str(self.tmp / "env")
        try:
            self.assertEqual(gm.Settings().show, self.tmp / "env")  # the shell setting still wins
        finally:
            del os.environ["GROOVE_SHOW"]

    def test_unplugged_drive_stops(self):
        self.st.show = Path("/Volumes/not-a-real-drive-xyz/show")
        with self.assertRaises(SystemExit):
            gm.check_show_folder(self.st)


    def test_machine_settings_written_and_read_by_visuals(self):
        gm.cmd_machine(["width=1280", "height=720", "fps=30"])
        sys.path.insert(0, str(HERE.parent / "visuals"))
        try:
            import vis_core
        except ImportError:
            self.skipTest("visuals libraries not installed")
        self.assertEqual(vis_core.machine_settings(), {"width": 1280, "height": 720, "fps": 30})
        with self.assertRaises(SystemExit):
            gm.cmd_machine(["colors=7"])
        gm.cmd_machine(["clear"])
        self.assertEqual(vis_core.machine_settings(), {})


class TestNames(unittest.TestCase):
    def test_tidy(self):
        self.assertEqual(gm.tidy_name("IMG 2041 (Copy).JPG"), "img_2041_copy.jpg")
        self.assertEqual(gm.tidy_name("Lozenge 13.png"), "lozenge_13.png")
        self.assertEqual(gm.tidy_name("???.png"), "untitled.png")

    def test_keeps_extension(self):
        self.assertEqual(gm.with_ext("sun_olive", "a8f3.png"), "sun_olive.png")
        self.assertEqual(gm.with_ext("sun_olive.png", "a8f3.png"), "sun_olive.png")

    def test_kinds(self):
        self.assertEqual(gs.kind_of("a.PNG"), "art")
        self.assertEqual(gs.kind_of("a.mp4"), "clips")
        self.assertIsNone(gs.kind_of("notes.txt"))


class TestServer(Base):
    def test_approve_moves_into_library(self):
        self.stage("dl/x83hf.png")
        res = gm.remote(self.st, "approve", "dl/x83hf.png", "lozenge_13.png")
        self.assertEqual(res["to"], os.path.join("approved", "art", "lozenge_13.png"))
        self.assertTrue(Path(self.root, "approved/art/lozenge_13.png").exists())
        self.assertFalse(Path(self.root, "staging/dl").exists())  # emptied folder tidied away

    def test_approve_adds_missing_extension(self):
        self.stage("q.png")
        res = gm.remote(self.st, "approve", "q.png", "sun")
        self.assertTrue(res["to"].endswith("sun.png"))

    def test_approve_refuses_clash_and_escape(self):
        self.stage("a.png")
        self.stage("b.png")
        gm.remote(self.st, "approve", "a.png", "same.png")
        with self.assertRaises(RuntimeError):
            gm.remote(self.st, "approve", "b.png", "same.png")
        with self.assertRaises(RuntimeError):
            gm.remote(self.st, "approve", "b.png", "../evil.png")
        with self.assertRaises(RuntimeError):
            gm.remote(self.st, "approve", "../approved/art/same.png", "x.png")
        self.assertTrue(Path(self.root, "staging/b.png").exists())

    def test_reject_and_undo(self):
        self.stage("c.png")
        res = gm.remote(self.st, "reject", "c.png")
        self.assertTrue(res["to"].startswith("rejected" + os.sep))
        self.assertFalse(Path(self.root, "staging/c.png").exists())
        gm.remote(self.st, "move", res["to"], res["from"])
        self.assertTrue(Path(self.root, "staging/c.png").exists())

    def test_old_rejects_emptied(self):
        old = Path(self.root, "rejected", "2020-01-01")
        old.mkdir(parents=True)
        (old / "x.png").write_bytes(b"x")
        os.utime(old, (0, 0))
        self.assertEqual(gs.purge_rejected(self.root), 1)
        self.assertFalse(old.exists())

    def test_manifest_and_status(self):
        self.stage("a.png")
        self.stage("b.png")
        gm.remote(self.st, "approve", "a.png", "one.png")
        m = gm.remote(self.st, "manifest")
        self.assertEqual(list(m["art"]), ["one.png"])
        s = gm.remote(self.st, "status")
        self.assertEqual((s["staging"], s["art"], s["clips"]), (1, 1, 0))

    def test_pack_lists_staged_files(self):
        self.stage("one.png")
        self.stage("sub/two.png", "blue")
        Path(self.root, "staging/readme.txt").write_text("hi")
        with tempfile.TemporaryDirectory() as d:
            items = gm.fetch_pack(self.st, d)
            rels = sorted(it["rel"] for it in items)
            self.assertEqual(rels, ["one.png", "readme.txt", os.path.join("sub", "two.png")])
            if FFMPEG:
                pics = [it for it in items if it["kind"] == "art"]
                for it in pics:
                    self.assertTrue((Path(d) / "thumbs" / it["thumb"]).exists())
                    self.assertEqual((it["w"], it["h"]), (320, 200))

    @unittest.skipUnless(FFMPEG, "ffmpeg not installed")
    def test_clip_preview_is_a_grid(self):
        p = Path(self.root, "staging", "clip.mp4")
        make_clip(p)
        with tempfile.TemporaryDirectory() as d:
            items = gm.fetch_pack(self.st, d)
            it = items[0]
            self.assertEqual(it["kind"], "clips")
            self.assertGreater(it["seconds"], 2)
            thumb = Path(d) / "thumbs" / it["thumb"]
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height",
                                "-of", "json", str(thumb)], capture_output=True, text=True)
            s = json.loads(r.stdout)["streams"][0]
            self.assertEqual(s["width"], 720)  # two 360 wide frames side by side

    def test_previews_dropped_when_files_leave(self):
        self.stage("one.png")
        with tempfile.TemporaryDirectory() as d:
            gm.fetch_pack(self.st, d)
        gm.remote(self.st, "reject", "one.png")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(gm.fetch_pack(self.st, d), [])
        self.assertEqual([f for f in os.listdir(Path(self.root, "thumbs")) if f.endswith(".jpg")], [])


class TestReviewSteps(Base):
    """The review window's decisions, without opening a window."""
    def test_approve_rename_reject_undo(self):
        from groove_review import Review
        for n in ("a1.png", "B 2.png", "c3.png"):
            self.stage(n)
        with tempfile.TemporaryDirectory() as d:
            r = Review(self.st, gm.fetch_pack(self.st, d), d)
            self.assertEqual(r.target_name(r.items[1]), "b_2.png")
            r.approve()                      # a1.png as is
            self.assertEqual(r.i, 1)
            r.approve("Sun Olive")           # renamed
            r.reject()                       # c3.png
            self.assertEqual(r.left(), 0)
            r.undo()
            self.assertTrue(Path(self.root, "staging/c3.png").exists())
            self.assertEqual(r.left(), 1)
            r.i = 0
            r.approve()                      # already moved: the server says so, nothing breaks
            self.assertTrue(r.msg_bad)
        self.assertEqual(sorted(os.listdir(Path(self.root, "approved/art"))), ["a1.png", "sun_olive.png"])


@unittest.skipUnless(RSYNC, "rsync not installed")
class TestCopies(Base):
    def test_stage_then_sync(self):
        src = self.tmp / "new"
        src.mkdir()
        make_picture(src / "Fresh One.png")
        (src / "notes.txt").write_text("x")
        self.assertEqual(gm.cmd_stage(self.st, [str(src / "Fresh One.png"), str(src / "notes.txt")]), 0)
        self.assertTrue(Path(self.root, "staging/Fresh One.png").exists())
        self.assertFalse(Path(self.root, "staging/notes.txt").exists())
        gm.remote(self.st, "approve", "Fresh One.png", "fresh_one.png")
        self.assertEqual(gm.cmd_sync(self.st), 0)
        self.assertTrue((self.show / "art" / "fresh_one.png").exists())

    def test_sync_clean_moves_extras_aside(self):
        self.stage("a.png")
        gm.remote(self.st, "approve", "a.png", "keep.png")
        (self.show / "art").mkdir(parents=True)
        make_picture(self.show / "art" / "old.png")
        gm.cmd_sync(self.st)
        self.assertTrue((self.show / "art" / "old.png").exists())  # only reported without --clean
        gm.cmd_sync(self.st, clean=True)
        self.assertFalse((self.show / "art" / "old.png").exists())
        self.assertTrue((self.show / "removed" / "old.png").exists())

    def test_seed(self):
        lib = self.tmp / "lib"
        (lib / "art").mkdir(parents=True)
        make_picture(lib / "art" / "psmith1.png")
        self.assertEqual(gm.cmd_seed(self.st, str(lib)), 0)
        self.assertTrue(Path(self.root, "approved/art/psmith1.png").exists())

    def test_sync_refuses_empty_library(self):
        self.assertEqual(gm.cmd_sync(self.st), 1)


@unittest.skipUnless(RSYNC, "rsync not installed")
class TestCodeUpdate(Base):
    """The iMac leaves its code on the server; a show machine without git takes it."""
    def make_repo(self, name, files):
        d = self.tmp / name
        for rel, text in files.items():
            p = d / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
        return d

    def test_publish_then_fetch(self):
        imac = self.make_repo("imac", {"install.sh": "new", "visuals/vis_render.py": "v2",
                                       ".git/HEAD": "imac git", "show/show.toml": "example",
                                       "visuals/__pycache__/x.pyc": "junk"})
        mbp = self.make_repo("mbp", {"install.sh": "old", "visuals/vis_render.py": "v1",
                                     "visuals/gone.py": "removed upstream", ".git/HEAD": "mbp git",
                                     "show/show.toml": "older show", "show/shuffle.db": "its own"})
        self.assertEqual(gm.publish_code(self.st, imac), 0)
        self.assertTrue(gm.remote(self.st, "status")["code"])
        self.assertEqual(gm.fetch_code(self.st, mbp), 0)
        self.assertEqual((mbp / "visuals/vis_render.py").read_text(), "v2")
        self.assertFalse((mbp / "visuals/gone.py").exists())
        self.assertEqual((mbp / ".git/HEAD").read_text(), "mbp git")              # left alone
        self.assertEqual((mbp / "show/show.toml").read_text(), "example")     # the show travels too
        self.assertEqual((mbp / "show/shuffle.db").read_text(), "its own")    # play counts stay
        self.assertFalse((mbp / "visuals/__pycache__").exists())
        self.assertTrue((mbp / gm.VERSION_FILE).exists())

    def test_fetch_with_nothing_published_says_so(self):
        mbp = self.make_repo("mbp", {"install.sh": "old"})
        with self.assertRaises(SystemExit):
            gm.fetch_code(self.st, mbp)

    def test_no_git_folder_means_no_git(self):
        self.assertFalse(gm.has_git(self.make_repo("plain", {"install.sh": "x"})))


class TestRepoShow(Base):
    """The show lives in the repo; each machine's show folder gets an up to date copy."""
    def setUp(self):
        super().setUp()
        self.repo = self.tmp / "repo"
        (self.repo / "show").mkdir(parents=True)
        self.show = self.st.show
        self.quiet = lambda m: None

    def put(self, text):
        (self.repo / "show" / "show.toml").write_text(text)

    def local(self):
        return (self.show / "show.toml").read_text()

    def test_first_time_copies(self):
        self.put("a = 1\n")
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        self.assertEqual(self.local(), "a = 1\n")

    def test_new_version_replaces_untouched_copy(self):
        self.put("a = 1\n")
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        self.put("a = 2\n")
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        self.assertEqual(self.local(), "a = 2\n")

    def test_local_change_kept_until_saved(self):
        self.put("a = 1\n")
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        (self.show / "show.toml").write_text("a = 9\n")      # tweaked here
        said = []
        gm.apply_repo_show(self.st, self.repo, said.append)
        self.assertEqual(self.local(), "a = 9\n")
        self.assertTrue(any("not yet in GitHub" in m for m in said))

    def test_both_changed_takes_github_and_keeps_local(self):
        self.put("a = 1\n")
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        (self.show / "show.toml").write_text("a = 9\n")
        self.put("a = 2\n")
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        self.assertEqual(self.local(), "a = 2\n")
        kept = list(self.show.glob("show.toml.before-update-*"))
        self.assertEqual([k.read_text() for k in kept], ["a = 9\n"])

    def test_eye_markings_and_never_list_come_along(self):
        self.put("a = 1\n")
        gm.write_json(self.repo / "show" / "eyes.json", {"a.png|1": [0.1, 0.2, 0.3, 0.4]})
        gm.write_json(self.repo / "show" / "never.json", {"ugly.png": "2026-12-12"})
        self.show.mkdir(parents=True, exist_ok=True)
        gm.write_json(self.show / "eyes.json", {"b.png|2": None})    # marked here, not saved yet
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        self.assertEqual(set(gm.read_json(self.show / "eyes.json", {})), {"a.png|1", "b.png|2"})
        self.assertEqual(set(gm.read_never(self.show / "shuffle.db")), {"ugly.png"})

    def test_show_that_was_here_first_is_never_replaced(self):
        self.put("example = 1\n")
        self.show.mkdir(parents=True, exist_ok=True)
        (self.show / "show.toml").write_text("the real show\n")       # from before the show was in git
        gm.apply_repo_show(self.st, self.repo, self.quiet)
        self.assertEqual(self.local(), "the real show\n")

    def test_unplugged_drive_left_alone(self):
        self.put("a = 1\n")
        self.st.show = Path("/Volumes/not-a-real-drive-xyz/show")
        self.assertEqual(gm.apply_repo_show(self.st, self.repo, self.quiet), 1)
        self.assertFalse(Path("/Volumes/not-a-real-drive-xyz").exists())

    def test_save_needs_git(self):
        said = []
        self.assertEqual(gm.cmd_save(self.st, "x", self.repo, said.append), 1)
        self.assertTrue(any("needs a machine with git" in m for m in said))


@unittest.skipUnless(RSYNC and shutil.which("git"), "rsync or git not installed")
class TestSave(Base):
    """groove-save on the iMac: show folder changes go into GitHub."""
    def git(self, *args, cwd=None):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c",
                               "init.defaultBranch=main"] + list(args), cwd=cwd,
                              capture_output=True, text=True, check=True).stdout

    def test_save_commits_and_pushes(self):
        hub = self.tmp / "hub.git"
        self.git("init", "-q", "--bare", str(hub))
        repo = self.tmp / "imac"
        self.git("clone", "-q", str(hub), str(repo))
        (repo / "show").mkdir()
        (repo / "show" / "show.toml").write_text("a = 1\n")
        (repo / "install.sh").write_text("true\n")
        self.git("add", ".", cwd=repo)
        self.git("commit", "-q", "-m", "start", cwd=repo)
        self.git("push", "-q", "origin", "HEAD:main", cwd=repo)
        self.git("branch", "-q", "--set-upstream-to=origin/main", cwd=repo)
        gm.apply_repo_show(self.st, repo, lambda m: None)
        (self.st.show / "show.toml").write_text("a = 2\n")             # tweaked
        gm.write_json(self.st.show / "eyes.json", {"c.png|3": [0.5, 0.5, 0.2, 0.1]})
        self.assertEqual(gm.cmd_save(self.st, "faster colors", repo, lambda m: None), 0)
        log = self.git("--git-dir", str(hub), "log", "-1", "--format=%s", "main")
        self.assertEqual(log.strip(), "faster colors")
        shown = self.git("--git-dir", str(hub), "show", "main:show/show.toml")
        self.assertEqual(shown, "a = 2\n")
        said = []
        gm.cmd_save(self.st, "again", repo, said.append)
        self.assertTrue(any("Nothing new" in m for m in said))


if __name__ == "__main__":
    unittest.main()
