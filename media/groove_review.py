"""groove-review: look over staged files and decide what joins the show library.

Only small previews come to this machine; every approve, rename and reject happens on
the server. Opens a window; the keys are shown at the bottom of it.
"""
import os
from pathlib import Path

from groove_media import fetch_pack, remote, tidy_name, with_ext

W, H = 1180, 820
PANEL = 150
KEYS = "A approve   R rename + approve   X reject   S or Right skip   Left back   U undo   Q quit"


def fmt_size(n):
    return "%.1f MB" % (n / 1e6) if n >= 1e5 else "%d KB" % max(1, n // 1000)


def describe(it):
    bits = [("picture" if it["kind"] == "art" else "video" if it["kind"] == "clips" else "not a picture or video")]
    if it.get("w"):
        bits.append("%sx%s" % (it["w"], it["h"]))
    if it["kind"] == "clips" and it.get("seconds"):
        bits.append("%.0f s" % it["seconds"])
    bits.append(fmt_size(it["size"]))
    return "   ".join(bits)


class Review:
    def __init__(self, st, items, folder):
        self.st, self.items, self.folder = st, items, Path(folder)
        self.i = 0
        self.done = []          # undo stack: (index, server result)
        self.msg, self.msg_bad = "", False
        self.typing = None      # rename text while typing
        self.cache = {}

    # ---- actions, all on the server ----
    def target_name(self, it, typed=None):
        base = os.path.basename(it["rel"])
        return tidy_name(with_ext(typed, base)) if typed is not None else tidy_name(base)

    def approve(self, typed=None):
        it = self.items[self.i]
        name = self.target_name(it, typed)
        try:
            res = remote(self.st, "approve", it["rel"], name)
        except RuntimeError as e:
            return self.say(str(e), bad=True)
        it["state"] = "approved as " + os.path.basename(res["to"])
        self.done.append((self.i, res))
        self.say("approved: %s" % res["to"])
        self.next_open()

    def reject(self):
        it = self.items[self.i]
        try:
            res = remote(self.st, "reject", it["rel"])
        except RuntimeError as e:
            return self.say(str(e), bad=True)
        it["state"] = "rejected"
        self.done.append((self.i, res))
        self.say("rejected (kept 30 days on the server in %s)" % os.path.dirname(res["to"]))
        self.next_open()

    def undo(self):
        if not self.done:
            return self.say("nothing to undo")
        i, res = self.done.pop()
        try:
            remote(self.st, "move", res["to"], res["from"])
        except RuntimeError as e:
            return self.say("could not undo: %s" % e, bad=True)
        self.items[i].pop("state", None)
        self.i = i
        self.say("undone, back in staging")

    # ---- moving around ----
    def next_open(self):
        n = len(self.items)
        for step in range(1, n + 1):
            j = (self.i + step) % n
            if "state" not in self.items[j]:
                self.i = j
                return
        self.i = min(self.i + 1, n - 1)

    def say(self, text, bad=False):
        self.msg, self.msg_bad = text, bad

    def left(self):
        return sum(1 for it in self.items if "state" not in it)

    # ---- drawing ----
    def picture(self, pg, it):
        key = it.get("thumb")
        if key not in self.cache:
            surf = None
            if key and (self.folder / "thumbs" / key).exists():
                try:
                    surf = pg.image.load(str(self.folder / "thumbs" / key)).convert()
                except pg.error:
                    surf = None
            self.cache[key] = surf
        return self.cache[key]

    def draw(self, pg, screen, fonts):
        big, small = fonts
        screen.fill((18, 18, 22))
        it = self.items[self.i]
        pic = self.picture(pg, it)
        area_h = H - PANEL
        if pic:
            pw, ph = pic.get_size()
            s = min((W - 40) / pw, (area_h - 30) / ph)
            surf = pg.transform.smoothscale(pic, (max(1, int(pw * s)), max(1, int(ph * s))))
            screen.blit(surf, ((W - surf.get_width()) // 2, (area_h - surf.get_height()) // 2 + 5))
        else:
            t = big.render("no preview (is ffmpeg on the server?)", True, (150, 150, 150))
            screen.blit(t, ((W - t.get_width()) // 2, area_h // 2))
        y = area_h + 8
        head = "%d of %d   (%d left)   %s" % (self.i + 1, len(self.items), self.left(), it["rel"])
        screen.blit(big.render(head, True, (235, 235, 235)), (20, y))
        y += 32
        line = describe(it)
        if "state" in it:
            line += "      " + it["state"]
        screen.blit(small.render(line, True, (170, 170, 180)), (20, y))
        y += 28
        if self.typing is not None:
            shown = self.target_name(it, self.typing) if self.typing.strip() else "(type a name)"
            screen.blit(big.render("new name: " + self.typing + "_", True, (255, 220, 120)), (20, y))
            screen.blit(small.render("saved as " + shown + "    Enter to approve, Esc to cancel",
                                     True, (200, 180, 120)), (20, y + 30))
        else:
            screen.blit(small.render("A saves it as  " + self.target_name(it), True, (140, 200, 140)), (20, y))
            screen.blit(small.render(self.msg, True, (240, 110, 110) if self.msg_bad else (140, 190, 240)), (20, y + 24))
            screen.blit(small.render(KEYS, True, (120, 120, 130)), (20, H - 26))
        pg.display.flip()

    # ---- keys ----
    def key(self, pg, ev):
        if self.typing is not None:
            if ev.key == pg.K_RETURN:
                text, self.typing = self.typing.strip(), None
                if text:
                    self.approve(text)
            elif ev.key == pg.K_ESCAPE:
                self.typing = None
            elif ev.key == pg.K_BACKSPACE:
                self.typing = self.typing[:-1]
            elif ev.unicode and ev.unicode.isprintable():
                self.typing += ev.unicode
            return True
        k = ev.key
        handled = "state" in self.items[self.i]
        if k in (pg.K_q, pg.K_ESCAPE):
            return False
        if k in (pg.K_RIGHT, pg.K_s, pg.K_SPACE):
            self.i = (self.i + 1) % len(self.items)
            self.say("")
        elif k == pg.K_LEFT:
            self.i = (self.i - 1) % len(self.items)
            self.say("")
        elif k == pg.K_u:
            self.undo()
        elif handled and k in (pg.K_a, pg.K_RETURN, pg.K_r, pg.K_x):
            self.say("already decided; U undoes the last one", bad=True)
        elif self.items[self.i]["kind"] is None and k in (pg.K_a, pg.K_RETURN, pg.K_r):
            self.say("not a picture or video; X rejects it", bad=True)
        elif k in (pg.K_a, pg.K_RETURN):
            self.approve()
        elif k == pg.K_r:
            self.typing = os.path.splitext(self.target_name(self.items[self.i]))[0]
        elif k == pg.K_x:
            self.reject()
        return True


def review(st, folder):
    print("Getting previews from the server...")
    items = fetch_pack(st, folder)
    if not items:
        print("Nothing waiting for review.")
        return 0
    print("%d waiting for review." % len(items))
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame as pg
    pg.init()
    pg.key.set_repeat(400, 40)
    screen = pg.display.set_mode((W, H))
    pg.display.set_caption("groove-review")
    fonts = (pg.font.SysFont(None, 30), pg.font.SysFont(None, 22))
    r = Review(st, items, folder)
    clock = pg.time.Clock()
    running = True
    while running:
        for ev in pg.event.get():
            if ev.type == pg.QUIT:
                running = False
            elif ev.type == pg.KEYDOWN:
                running = r.key(pg, ev)
        if running:
            r.draw(pg, screen, fonts)
        clock.tick(30)
    pg.quit()
    approved = sum(1 for it in items if it.get("state", "").startswith("approved"))
    rejected = sum(1 for it in items if it.get("state") == "rejected")
    print("approved %d, rejected %d, %d still waiting." % (approved, rejected, r.left()))
    if approved:
        print("Show machines pick up the new ones with groove-sync.")
    return 0
