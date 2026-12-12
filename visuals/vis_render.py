"""Groovelab26 MIDI driven visuals: the show app.

Listens to the MPC (visual track on one channel, drums on another, MIDI clock)
and renders a fixed 1920x1080 frame: in a window on the iMac for rehearsal,
fullscreen on the projector at the gig.

Usage:
    python3 vis_render.py show.toml               # rehearsal window
    python3 vis_render.py show.toml --fullscreen --display 1
    python3 vis_render.py --list-ports

Keys: Esc quit, 1-9 trigger the current song's items in note order,
Space fake kick, N next shuffle piece, X drop the shuffle piece for good.
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import random
import sys
import time

import moderngl
import numpy as np
import pygame
import rtmidi

from vis_core import (FRACTAL_KINDS, GENERATED_KINDS, PALETTES, TEXT_KINDS, Item, MidiState,
                      beat_pulse, decay, dive_zoom, generated_item, julia_c,
                      layer_matrix, load_show, one_in, pick_twist, roll_pulse, turn_in, eye_view, eye_arc, turns_from_start, blackout_fill_color, dance_flipped,
                      blackout_window)
from vis_color import OKHSL_GLSL
from vis_eyes import EyeFinder, box_from_clicks
from vis_media import ArraySource, ClipPool, ClipSource, ImageSource, blackout_ranks, ground_color, is_colorless, line_color
from vis_shuffle import Shuffle
from vis_text import TextScreen, make_feed

VERT = """
#version 330
in vec2 in_pos;
out vec2 uv;
void main() { uv = in_pos * 0.5 + 0.5; gl_Position = vec4(in_pos, 0.0, 1.0); }
"""

FRAG = """
#version 330
uniform sampler2D tex_cur;
uniform sampler2D tex_prev;
uniform sampler2D tex_fb;
uniform sampler2D mask_cur, mask_prev;   // blackout: which cell goes dark when (0 = stays lit)
uniform vec3 black_cur, black_prev;      // blackout: progress in drum hits, cells in the cycle, cells dark at once
uniform vec3 fill_cur, fill_prev;        // blackout: what a cell fills with (the picture's own background)
uniform mat2 fit_cur;   // screen offset -> texture offset (fit, mirror, turn)
uniform mat2 fit_prev;
uniform vec2 at_cur, at_prev;   // texture point at the screen centre (0.5, 0.5 unless zooming to eyes)
uniform float gain_cur, gain_prev, xfade, zoom, hue, kaleido, feedback;
uniform float rgb_split, brightness, drift, time;
uniform float mirror_amount, mirror_angle;
uniform float mirror_cur, mirror_prev;   // 1 = this layer follows the color mirroring
uniform float turn_cur, turn_prev;       // 0 = original colors (a new picture), 1 = fully turning
uniform float colorize_cur, colorize_prev;  // 1 = color this layer by lightness (black and white art)
uniform float col_hue, col_span, col_sat, col_low, col_high;
uniform float keep_white;   // near whites at or above this okhsl lightness don't turn (0 = off)
in vec2 uv;
out vec4 frag;
//OKHSL

vec2 kal(vec2 p, float n) {
    if (n < 1.5) return p;
    vec2 c = p - 0.5;
    float a = atan(c.y, c.x);
    float r = length(c);
    float seg = 6.2831853 / n;
    a = mod(a, seg);
    a = abs(a - seg * 0.5);
    return vec2(cos(a), sin(a)) * r + 0.5;
}

vec3 hue_rotate(vec3 c, float h) {
    const mat3 to_yiq = mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312);
    const mat3 to_rgb = mat3(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703);
    vec3 yiq = to_yiq * c;
    float a = h * 6.2831853;
    yiq.yz = mat2(cos(a), sin(a), -sin(a), cos(a)) * yiq.yz;
    return to_rgb * yiq;
}

// a black and white picture gets color from its own lightness: it takes a hue from how light it is,
// so shadows and highlights differ and the mirroring has color to turn. Pure black and white can't
// hold color, so lightness is squeezed into col_low..col_high first: black becomes a deep color,
// white a light one (a duotone for geometric black and white art), and the order of light and
// dark is kept everywhere
vec3 colorize(vec3 c) {
    vec3 lin = vec3(srgb_to_lin(clamp(c.r, 0.0, 1.0)), srgb_to_lin(clamp(c.g, 0.0, 1.0)),
                    srgb_to_lin(clamp(c.b, 0.0, 1.0)));
    float l = clamp(ok_toe(lin_to_oklab(lin).x), 0.0, 1.0);
    return okhsl_to_srgb(vec3(fract(col_hue + l * col_span), col_sat, mix(col_low, col_high, l)));
}

vec3 layer(sampler2D t, mat2 fit, vec2 at, vec2 p, float split) {
    vec2 q = fit * (p - 0.5) + at;
    vec2 o = fit * vec2(split, 0.0);
    vec2 inside = step(vec2(0.0), q) * step(q, vec2(1.0));  // black outside the piece
    return vec3(texture(t, q + o).r, texture(t, q).g, texture(t, q - o).b) * inside.x * inside.y;
}

float cell_dark(float rank, vec3 bl) {   // same sum as blackout_dark
    if (rank < 0.5 || rank > bl.z + 0.5 || bl.x <= 0.0 || bl.y < 1.0) return 0.0;
    return smoothstep(0.0, 1.0, clamp(bl.x - rank + 1.0, 0.0, 1.0));   // filled cells stay filled
}

float dark(sampler2D m, mat2 fit, vec2 at, vec2 p, vec3 bl) {
    if (bl.x <= 0.0) return 0.0;
    vec2 q = fit * (p - 0.5) + at;
    vec2 here = texture(m, q).rg * 255.0;
    float d = cell_dark(floor(here.r + 0.5), bl);
    if (here.g > 0.5) return d;   // the solid inside of a cell: only its own fill
    // lines and edges: as dark as the darkest filled cell just round them, so nothing of a
    // filled cell's old color is left showing at its edge, however the picture was smoothed
    vec2 px = 1.0 / vec2(textureSize(m, 0));
    float r = 2.5;   // texels: just enough to cover a smoothed edge, no more
    for (int i = 0; i < 12; i++) {
        float ang = 6.2831853 * float(i) / 12.0;
        for (int j = 1; j <= 2; j++) {
            vec2 off = vec2(cos(ang), sin(ang)) * r * float(j) * 0.5 * px;
            d = max(d, cell_dark(floor(texture(m, q + off).r * 255.0 + 0.5), bl));
        }
    }
    return d;
}

void main() {
    vec2 p = (uv - 0.5) / zoom;
    p += drift * 0.03 * vec2(sin(time * 0.11), cos(time * 0.07));
    p = kal(p + 0.5, kaleido);
    float s = rgb_split * 0.012;
    vec3 a = layer(tex_cur, fit_cur, at_cur, p, s) * gain_cur;
    vec3 b = layer(tex_prev, fit_prev, at_prev, p, s) * gain_prev;
    // near whites in color pieces keep their own look: white paper stays white through the turning
    float ka = colorize_cur > 0.5 ? 0.0 : white_keep(a, keep_white);
    float kb = colorize_prev > 0.5 ? 0.0 : white_keep(b, keep_white);
    vec3 a0 = a, b0 = b;
    if (colorize_cur > 0.5) a = colorize(a);
    if (colorize_prev > 0.5) b = colorize(b);
    if (mirror_amount > 0.0) {
        if (mirror_cur > 0.5) a = mix(a, color_mirror(a, mirror_angle), mirror_amount * turn_cur);
        if (mirror_prev > 0.5 && xfade < 1.0) b = mix(b, color_mirror(b, mirror_angle), mirror_amount * turn_prev);
    }
    // the hue knob turns colors too, so a true colors layer (mirror = false) skips it as well
    if (mirror_cur > 0.5) a = mix(a, hue_rotate(a, hue), turn_cur);
    if (mirror_prev > 0.5) b = mix(b, hue_rotate(b, hue), turn_prev);
    a = mix(a, a0, ka);
    b = mix(b, b0, kb);
    // filled cells cover each color layer where that layer is sampled, so the shimmer's
    // red / blue split never lets a sliver of the cell's own color show round the fill
    vec2 sx = vec2(s, 0.0);
    vec3 da = vec3(dark(mask_cur, fit_cur, at_cur, p + sx, black_cur), dark(mask_cur, fit_cur, at_cur, p, black_cur),
                   dark(mask_cur, fit_cur, at_cur, p - sx, black_cur));
    vec3 db = vec3(dark(mask_prev, fit_prev, at_prev, p + sx, black_prev), dark(mask_prev, fit_prev, at_prev, p, black_prev),
                   dark(mask_prev, fit_prev, at_prev, p - sx, black_prev));
    a = mix(a, fill_cur, da);
    b = mix(b, fill_prev, db);
    vec3 col = mix(b, a, xfade);
    vec3 fb = texture(tex_fb, (uv - 0.5) * 0.985 + 0.5).rgb;  // trails are already mirrored
    col = mix(col, max(col, fb * 0.96), feedback);
    col = clamp(col * brightness, 0.0, 1.0);
    frag = vec4(col, 1.0);
}
"""

FRAG_FRACTAL = """
#version 330
uniform int mode;          // 0 mandelbrot, 1 julia
uniform vec2 center;
uniform float scale;       // height of the view in the complex plane
uniform float aspect;
uniform vec2 jc;           // julia constant
uniform int max_iter;
uniform float color_phase, color_bands;
uniform vec3 palette;
uniform int pal_okhsl;     // 1: hue round the okhsl wheel at steady saturation and lightness
uniform float pal_sat, pal_light;
uniform int ss;            // samples per pixel each way (2 = 4 samples): smooths the shimmer
uniform vec2 px;           // one pixel, in uv
uniform int log_color;     // 1: color by the log of the detail, so bands don't crowd as it dives
in vec2 uv;
out vec4 frag;
//OKHSL
vec3 shade(vec2 at) {
    vec2 p = (at - 0.5) * vec2(aspect, 1.0) * scale + center;
    vec2 z = mode == 0 ? vec2(0.0) : p;
    vec2 c = mode == 0 ? p : jc;
    float n = 0.0;
    float r2 = 0.0;
    for (int i = 0; i < 2000; i++) {
        if (i >= max_iter) break;
        z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        r2 = dot(z, z);
        if (r2 > 256.0) break;
        n += 1.0;
    }
    if (n >= float(max_iter)) return vec3(0.0);                // inside the set
    float smooth_n = max(n + 1.0 - log2(0.5 * log(r2)), 0.0);  // no banding
    float detail = log_color == 1 ? log2(smooth_n + 1.0) : smooth_n;
    float t = detail * color_bands + color_phase;
    return pal_okhsl == 1 ? okhsl_to_srgb(vec3(fract(t), pal_sat, pal_light))
                          : 0.5 + 0.5 * cos(6.2831853 * (t + palette));
}

void main() {
    int n = max(ss, 1);
    vec3 sum = vec3(0.0);
    for (int i = 0; i < 4; i++) {
        if (i >= n) break;
        for (int j = 0; j < 4; j++) {
            if (j >= n) break;
            sum += shade(uv + (vec2(i, j) + 0.5 - 0.5 * float(n)) / float(n) * px);
        }
    }
    frag = vec4(sum / float(n * n), 1.0);
}
"""

FRAG = FRAG.replace("//OKHSL", OKHSL_GLSL)
FRAG_FRACTAL = FRAG_FRACTAL.replace("//OKHSL", OKHSL_GLSL)

BLIT = """
#version 330
uniform sampler2D tex;
in vec2 uv;
out vec4 frag;
void main() { frag = texture(tex, uv); }
"""


def set_u(prog, name, value):
    try:
        prog[name].value = value
    except KeyError:  # uniform optimized out by the driver
        pass


class Layer:
    def __init__(self, ctx, source, item=None, gain=1.0, mode="cover"):
        self.src, self.item, self.gain = source, item, gain
        self.mode = item.fit if item else mode
        self.turns, self.mirrored = 0, False
        self.follows_mirror = item.mirror if item else True
        self.colorize = False  # decided by the show when the layer is made (see Show.decide_colorize)
        f = source.frame
        h, w = f.shape[:2]
        self.size = (w, h)
        self.tex = ctx.texture((w, h), 3, f.tobytes())
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex.repeat_x = self.tex.repeat_y = False
        source.update(0.0)  # clear the initial changed flag

    def fit(self, out_aspect):
        """Matrix for the shader: cover fills the frame and crops, contain shows it all; plus any twist."""
        return layer_matrix(self.size[0] / self.size[1], out_aspect, self.mode, self.turns, self.mirrored)

    def update(self, dt, rate=1.0):
        if self.src.update(dt, rate):
            f = self.src.frame
            if (f.shape[1], f.shape[0]) == self.size:
                self.tex.write(f.tobytes())

    def release(self):
        self.tex.release()
        if getattr(self, "mask", None) is not None:
            self.mask.release()
        self.src.close()


class FractalLayer(Layer):
    """A Mandelbrot or Julia set drawn live into its own texture every frame.

    Each trigger starts fresh: the Mandelbrot dive begins at the top, the Julia morph at its start.
    Timing follows the band's tempo; the kick punch and hue knob apply on top as for art.
    """

    def __init__(self, app, item, gain=1.0):
        self.app, self.item, self.gain, self.src = app, item, gain, None
        self.mode = "cover"
        self.turns, self.mirrored = 0, False
        self.follows_mirror = item.mirror
        self.colorize = False
        s = item.params["resolution"]
        self.size = (max(64, round(app.W * s)), max(36, round(app.H * s)))
        self.tex = app.ctx.texture(self.size, 4)
        self.tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.tex.repeat_x = self.tex.repeat_y = False
        self.fbo = app.ctx.framebuffer(color_attachments=[self.tex])
        self.beats = 0.0

    def update(self, dt, rate=1.0):
        self.beats += dt * self.app.state.bpm / 60.0
        p, prm = self.app.fractal_prog, self.item.params
        if self.item.kind == "mandelbrot":
            set_u(p, "mode", 0)
            set_u(p, "center", tuple(prm["center"]))
            set_u(p, "scale", 3.0 / dive_zoom(self.beats, float(prm["dive_bars"]), float(prm["max_zoom"])))
        else:
            set_u(p, "mode", 1)
            set_u(p, "center", (0.0, 0.0))
            set_u(p, "scale", 3.0 / max(0.05, float(prm["zoom"])))
            set_u(p, "jc", julia_c(self.beats, float(prm["morph_bars"]), float(prm["radius"]), float(prm["start"])))
        set_u(p, "aspect", self.size[0] / self.size[1])
        set_u(p, "max_iter", int(prm["iterations"]))
        set_u(p, "color_phase", self.beats / max(1e-6, float(prm["color_bars"]) * 4.0))
        set_u(p, "color_bands", float(prm["color_bands"]))
        set_u(p, "ss", int(prm["smoothing"]))
        set_u(p, "px", (1.0 / self.size[0], 1.0 / self.size[1]))
        set_u(p, "log_color", 1 if prm.get("log_color") else 0)
        okhsl = PALETTES[prm["palette"]] is None
        set_u(p, "pal_okhsl", 1 if okhsl else 0)
        set_u(p, "palette", (0.0, 0.0, 0.0) if okhsl else PALETTES[prm["palette"]])
        set_u(p, "pal_sat", float(prm["saturation"]))
        set_u(p, "pal_light", float(prm["lightness"]))
        self.fbo.use()
        self.app.fractal_vao.render(moderngl.TRIANGLE_STRIP)

    def release(self):
        self.fbo.release()
        self.tex.release()


class TextLayer(Layer):
    """midi-monitor's looks (monitor, hex, binary) drawn live from the incoming MIDI onto an
    80 by 25 character screen, scaled up with crisp pixels like a CGA text monitor."""

    screen = None  # one shared TextScreen (font loading is slow-ish)

    def __init__(self, app, item, gain=1.0):
        if TextLayer.screen is None:
            TextLayer.screen = TextScreen()
        self.app, self.item, self.gain, self.src = app, item, gain, None
        self.mode = item.fit
        self.turns, self.mirrored = 0, False
        self.follows_mirror = item.mirror
        self.colorize = False
        self.feed = make_feed(item.kind, app.conn.name.split(":")[0] if app.conn.name else "MIDI")
        self.seq, _ = app.state.log_since(10 ** 18)        # start from now, not old history
        self.size = TextLayer.screen.size
        self.tex = app.ctx.texture(self.size, 3, TextLayer.screen.render([]).tobytes())
        self.tex.filter = (moderngl.NEAREST, moderngl.NEAREST)  # crisp pixel characters
        self.tex.repeat_x = self.tex.repeat_y = False
        self.next_draw = 0.0

    def update(self, dt, rate=1.0):
        self.seq, new = self.app.state.log_since(self.seq)
        for t, data in new:
            self.feed.feed(t - self.app.t0, data)
        now = time.monotonic()
        if self.feed.changed and now >= self.next_draw:  # at most 30 redraws a second
            self.tex.write(TextLayer.screen.render(self.feed.visible()).tobytes())
            self.feed.changed, self.next_draw = False, now + 1 / 30

    def release(self):
        self.tex.release()


def showing_name(item):
    """What the window title says is on screen: the file name, or the kind of live scene."""
    if item is None:
        return "black"
    if item.path is not None:
        return item.path.name
    return item.kind


class MidiConnection:
    """Finds the MPC port by name, and reconnects if the cable is pulled and replugged."""

    def __init__(self, state, port_match):
        self.state, self.match = state, port_match.lower()
        self.midi_in, self.name = None, None
        self._probe = rtmidi.MidiIn()
        self._next_poll = 0.0

    def _cb(self, event, _data=None):
        self.state.feed(event[0])

    def poll(self, now):
        if now < self._next_poll:
            return
        self._next_poll = now + 2.0
        ports = self._probe.get_ports()
        if self.midi_in is not None:
            if self.name not in ports:
                print(f"MIDI port lost: {self.name}", file=sys.stderr)
                self.midi_in.close_port()
                self.midi_in, self.name = None, None
            return
        for i, name in enumerate(ports):
            if self.match in name.lower():
                m = rtmidi.MidiIn()
                m.ignore_types(sysex=True, timing=False, active_sense=True)
                m.set_callback(self._cb)
                m.open_port(i)
                self.midi_in, self.name = m, name
                print(f"MIDI connected: {name}")
                return


class Show:
    def __init__(self, show, fullscreen=None, display=None):
        self.show = show
        o = show.output
        self.W, self.H = int(o["width"]), int(o["height"])
        self.aspect = self.W / self.H
        fullscreen = o["fullscreen"] if fullscreen is None else fullscreen
        display = int(o["display"] if display is None else display)

        m = show.midi
        self.state = MidiState(m["visual_channel"], m["drum_channel"], m["kick_notes"],
                               m["snare_notes"], m["hat_notes"])
        self.conn = MidiConnection(self.state, m["port"])

        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
        pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
        if sys.platform == "darwin":  # macOS only opens a modern OpenGL context with this flag
            pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)
        flags = pygame.OPENGL | pygame.DOUBLEBUF
        if fullscreen:
            size = pygame.display.get_desktop_sizes()[display]
            flags |= pygame.FULLSCREEN
        else:
            pw = int(o["preview_width"])
            size = (pw, round(pw / self.aspect))
            flags |= pygame.RESIZABLE
        pygame.display.set_mode(size, flags, display=display, vsync=1)
        self.mouse_default = not fullscreen
        pygame.mouse.set_visible(self.mouse_default)
        pygame.display.set_caption("Groovelab26 visuals")

        self.ctx = moderngl.create_context()
        quad = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.blit = self.ctx.program(vertex_shader=VERT, fragment_shader=BLIT)
        self.vao = self.ctx.vertex_array(self.prog, [(quad, "2f", "in_pos")])
        self.blit_vao = self.ctx.vertex_array(self.blit, [(quad, "2f", "in_pos")])
        self.fractal_prog = self.ctx.program(vertex_shader=VERT, fragment_shader=FRAG_FRACTAL)
        self.fractal_vao = self.ctx.vertex_array(self.fractal_prog, [(quad, "2f", "in_pos")])
        self.out_tex = [self.ctx.texture((self.W, self.H), 4) for _ in range(2)]
        for t in self.out_tex:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.fbos = [self.ctx.framebuffer(color_attachments=[t]) for t in self.out_tex]
        for f in self.fbos:
            f.use()
            f.clear(0, 0, 0, 1)
        self.ping = 0

        self.black = Layer(self.ctx, ArraySource.solid())
        self.no_mask = self.ctx.texture((1, 1), 1, b"\x00")
        self.blackout_cache = {}
        self.blackout_lines = {}
        self.blackout_seen, self.blackout_count = -1e9, 0
        self.t0 = time.monotonic()
        self.fallback = self.black
        if o["fallback"] and o["fallback"].exists():
            self.fallback = Layer(self.ctx, ImageSource(o["fallback"]), mode=o["fit"])
            self.decide_colorize(self.fallback, None)
        elif o["generate"]:
            self.fallback = FractalLayer(self, generated_item("julia"))  # no image: the Julia set
        self.gen_next = 0
        self.cur = self.prev = None
        self.showing = "-"  # what's on screen, for the window title
        self.xfade_t0 = 0.0
        self.image_cache = {}
        self.clip_pool = ClipPool()
        self.song = None
        self.select_song(0)
        self.mirror_beats = 0.0   # how far the color mirroring has travelled, in beats (either way)
        self.mirror_dir = 1.0     # which way it's turning: each new picture picks one at random,
        self.mirror_flip_at = None  # and it swings the other way every mirror_flip_bars
        self.beat_clock = 0.0  # beats since start, from the band's tempo; the shuffle counts bars on it
        self.fade_len = float(o["crossfade"])
        sc = show.shuffle
        self.shuffle = None
        self.eyes = None
        if sc.get("enabled"):
            skip = [o["fallback"]] if o["fallback"] else []
            self.eyes = EyeFinder(show.base / "eyes.json")
            self.shuffle = Shuffle(sc["clips"], show.base / "shuffle.db", art_folder=sc["art"], skip_files=skip,
                                   image_bars=int(sc["image_bars"]), max_clip_bars=int(sc["max_clip_bars"]),
                                   eyes_of=self.eyes.lookup if self.eyes else None, eye_chance=int(sc["eye_chance"]),
                                   eye_first_chance=int(sc["eye_first_chance"]), eye_first_times=int(sc["eye_first_times"]))
            if int(sc["eye_chance"]) > 0:  # look for eyes in every picture now, in the background
                self.eyes.want(e[0] for e in self.shuffle.pool().values() if e[1] == "image")
            print(f"shuffle: note {sc['note']} fills a gap (velocity = bars), note {sc['skip_note']} or N skips, "
                  f"X drops a piece for good; {len(self.shuffle.pool())} pieces in {sc['clips'].name} and {sc['art'].name}")
        self.marking = None  # E: the eye clicks so far, while marking eyes by hand
        self.view = None     # how the screen mapped onto the current picture last frame
        self.rng = random.Random()
        self.last_kick_t, self.last_beat, self.kind_of_pulse = -1e9, None, "normal"

    # ---- song and scene control ----
    def select_song(self, program):
        song = self.show.songs.get(program)
        if song is None:
            print(f"no song for program {program}", file=sys.stderr)
            return
        self.song = song
        self.image_cache = {}
        self.clip_pool.clear()
        for item in song.items.values():  # preload stills so triggers don't hit the disk
            if item.kind == "image" and item.path and item.path.exists():
                try:
                    self.image_cache[str(item.path)] = ImageSource(item.path).frame
                except Exception as e:
                    print(f"cannot load {item.path}: {e}", file=sys.stderr)
            elif item.kind == "clip" and item.path and item.path.exists():
                self.clip_pool.prepare(self._clip_key(item), self._clip_factory(item))  # opens in the background
        print(f"song {program}: {song.name} ({len(song.items)} items)")

    def make_source(self, item):
        if item.kind == "image":
            if str(item.path) in self.image_cache:
                return ArraySource.from_frame(self.image_cache[str(item.path)])
            return ImageSource(item.path)
        return self.clip_pool.take(self._clip_key(item), self._clip_factory(item))

    @staticmethod
    def _clip_key(item):
        return (str(item.path), item.start, item.end)

    @staticmethod
    def _clip_factory(item):
        return lambda: ClipSource(item.path, item.start, item.end)

    def trigger(self, item, vel, now, fade=None):
        gain = 1.0 if item is None else item.gain * (0.25 + 0.75 * vel)
        try:
            if item is not None and item.kind in FRACTAL_KINDS:
                layer = FractalLayer(self, item, gain)
            elif item is not None and item.kind in TEXT_KINDS:
                layer = TextLayer(self, item, gain)
            else:
                src = ArraySource.solid() if item is None else self.make_source(item)
                layer = Layer(self.ctx, src, item, gain)
        except Exception as e:
            print(f"trigger failed for note {item.note}: {e}", file=sys.stderr)
            return
        self.decide_colorize(layer, item)
        if type(layer) is Layer and item is not None and self.show.output["mirror_random_dir"]:
            self.mirror_dir = self.rng.choice((-1.0, 1.0))   # a new picture: either way round
            self.mirror_flip_at = None
        if type(layer) is Layer and item is not None:  # pictures and clips open in their own colors,
            if not turns_from_start(item.path, self.show.output["turn_from_start"]):  # unless listed
                layer.born = self.beat_clock
        if type(layer) is Layer and item is not None and item.kind == "image" and \
                turns_from_start(item.path, self.show.output["blackout"]):
            self.start_blackout(layer, item)
        if item is not None and item.twist and not turns_from_start(item.path, self.show.output["never_mirror"]):
            layer.turns, layer.mirrored = pick_twist(self.rng, int(self.show.output["twist_chance"]), item.twist)
        if self.prev is not None:
            self.prev.release()
        self.prev, self.cur = self.cur, layer
        self.showing = showing_name(item)
        self.xfade_t0 = now
        self.fade_len = float(self.show.output["crossfade"]) if fade is None else fade

    def start_blackout(self, layer, item):
        """Cells of this picture fade to black one by one (see blackout_ranks)."""
        key = str(item.path)
        if key not in self.blackout_cache:
            found = blackout_ranks(layer.src.frame, 1.0, self.rng, cores=True)  # every cell, random order
            self.blackout_cache[key] = found
        found = self.blackout_cache[key]
        if found is None:
            return
        ranks, core = found
        h, w = ranks.shape
        layer.mask = self.ctx.texture((w, h), 2, np.ascontiguousarray(np.dstack([ranks, core])).tobytes())
        layer.mask.filter = (moderngl.NEAREST, moderngl.NEAREST)
        layer.mask.repeat_x = layer.mask.repeat_y = False
        n = int(ranks.max())
        if key not in self.blackout_lines:
            self.blackout_lines[key] = line_color(layer.src.frame, ranks)
        layer.fill = blackout_fill_color(str(self.show.output["blackout_fill"]), ground_color(layer.src.frame),
                                         self.blackout_lines[key])
        layer.blackout = [0, -1e9, n, blackout_window(n, float(self.show.output["blackout_share"]))]  # hits, last hit time

    def blackout_hits(self, now):
        """Count the drum hits that move the blackout on, for the pictures on screen."""
        o = self.show.output
        hit = dict(zip(("kick", "snare", "hat"), self.state.hits())).get(str(o["blackout_on"]))
        if hit is None or hit.t <= self.blackout_seen:
            return
        self.blackout_seen = hit.t
        self.blackout_count += 1
        if self.blackout_count % max(1, int(o["blackout_every"])):
            return
        for layer in (self.cur, self.prev):
            bl = getattr(layer, "blackout", None)
            if bl is not None:
                bl[0] += 1
                bl[1] = now

    def decide_colorize(self, layer, item):
        """Black and white pictures and clips get colored by lightness: the piece's own colorize
        setting if it has one, otherwise automatically when it has almost no color of its own.
        Pieces kept in true colors (mirror = false) are left alone unless they ask for it."""
        if isinstance(layer, (FractalLayer, TextLayer)) or getattr(layer, "src", None) is None:
            layer.colorize = False
            return
        if item is not None and item.colorize is not None:
            layer.colorize = bool(item.colorize)
        elif not self.show.output["colorize"] or (item is not None and not item.mirror):
            layer.colorize = False
        else:
            layer.colorize = is_colorless(layer.src.frame)

    def handle(self, ev, now):
        kind = ev[0]
        sh, sc = self.shuffle, self.show.shuffle
        if kind == "note_on" and sh is not None and ev[1] == int(sc["note"]):
            pick = sh.start(self.beat_clock, round(ev[2] * 127), self.state.bpm)  # velocity = bars to fill
            if pick:
                self.show_pick(pick, now)
            else:
                print(f"shuffle: nothing to show yet; put clips in {sc['clips'].name}/ or pictures in {sc['art'].name}/")
            return
        if kind == "note_on" and sh is not None and ev[1] == int(sc["skip_note"]):
            self.shuffle_next(now)
            return
        if kind in ("note_on", "program") and sh is not None and sh.active:
            sh.stop()  # a scene took over; the piece on screen counts as shown
        if kind == "note_on":
            item = self.song.items.get(ev[1]) if self.song else None
            missing = item is None or (item.path is not None and not item.path.exists())
            if missing and self.show.output["generate"]:
                item = self.next_generated(ev[1])  # no art for this note: a live scene instead
            if item:
                self.trigger(item, ev[2], now)
        elif kind == "note_off" and self.cur and self.cur.item:
            if self.cur.item.note == ev[1] and self.cur.item.hold:
                self.trigger(None, 0, now)
        elif kind == "program":
            self.select_song(ev[1])
        elif kind in ("start", "stop", "continue", "locate"):
            print("transport:", *ev)

    # ---- the shuffle (after SoundTrack): fills between fixed scenes ----
    def item_for(self, pick):
        """A shuffled piece keeps any settings it has in show.toml (faces, true colors and so on)."""
        target = pick.path.resolve()
        for song in self.show.songs.values():
            for it in song.items.values():
                if it.path is not None and it.path.resolve() == target:
                    return dataclasses.replace(it, note=int(self.show.shuffle["note"]), hold=False, start=0.0, end=None)
        return Item(int(self.show.shuffle["note"]), pick.kind, pick.path, fit=self.show.output["fit"])

    def show_pick(self, pick, now, fade=None):
        self.trigger(self.item_for(pick), 1.0, now, fade)
        if pick.eyes and type(self.cur) is Layer:
            self.cur.eyes = (pick.eyes, self.beat_clock, 4 * pick.bars)
            self.showing += " (eyes)"
        print(f"shuffle: {pick.name} for {pick.bars} bars" + (", zooming in to the eyes" if pick.eyes else ""))
        nxt = self.shuffle.upcoming
        if nxt is not None and nxt.kind == "clip":  # open the next clip ahead of time
            it = self.item_for(nxt)
            self.clip_pool.prepare(self._clip_key(it), self._clip_factory(it))

    def _skip_fade(self):
        return float(self.show.shuffle["skip_fade_beats"]) * 60.0 / max(self.state.bpm, 1.0)

    def shuffle_next(self, now):
        if self.shuffle is None or not self.shuffle.active:
            return
        pick = self.shuffle.skip(self.beat_clock, self.state.bpm)
        if pick:
            self.show_pick(pick, now, self._skip_fade())

    def shuffle_never_again(self, now):
        if self.shuffle is None or not self.shuffle.active:
            return
        gone = self.shuffle.current.name
        pick = self.shuffle.never_again(self.beat_clock, self.state.bpm)
        print(f"shuffle: {gone} dropped for good (remove it from the never table in shuffle.db to bring it back)")
        if pick:
            self.show_pick(pick, now, self._skip_fade())

    def next_generated(self, note):
        kind = GENERATED_KINDS[self.gen_next % len(GENERATED_KINDS)]
        self.gen_next += 1
        return generated_item(kind, note)

    # ---- main loop ----
    def cc(self, name):
        return self.state.cc_value(self.show.cc_map[name], self.show.cc_defaults[name])

    def frame(self, now, dt, t_show):
        o = self.show.output
        offset_s = float(o["offset_ms"]) / 1000.0
        kick, _snare, hat = self.state.hits()

        # every so often a beat lands a bigger punch with a longer release
        # pulses come in three sizes, relative to a subtle normal one: medium now and then (1 in 8,
        # twice normal), big rarely (1 in 32, six times normal); and some kicks give none at all
        chance, size = int(o["big_pulse_chance"]), float(o["big_pulse_size"])
        med_chance, med_size = int(o["medium_pulse_chance"]), float(o["medium_pulse_size"])
        # and now and then a kick gives no pulse at all; a piece can have its own rate (fractals: 1 in 10)
        showing = self.cur if self.cur is not None else self.fallback
        own = getattr(getattr(showing, "item", None), "skip_pulse_chance", None)
        skip = int(own) if own is not None else int(o["skip_pulse_chance"])
        if o["pulse_source"] == "beat":
            beats = self.state.beats(now, offset_s)
            if int(beats) != self.last_beat:
                self.last_beat, self.kind_of_pulse = int(beats), roll_pulse(self.rng, chance, skip, med_chance)
            big = self.kind_of_pulse == "big"
            pulse = beat_pulse(beats, 3.0 if big else 6.0) if self.state.running else 0.0
        else:  # kick driven: offset can only delay, so only negative values apply
            if kick.t != self.last_kick_t:
                self.last_kick_t, self.kind_of_pulse = kick.t, roll_pulse(self.rng, chance, skip, med_chance)
            big = self.kind_of_pulse == "big"
            pulse = decay(now + min(0.0, offset_s), kick, 0.25 if big else 0.12)
        if self.kind_of_pulse == "skip":
            pulse = 0.0
        elif self.kind_of_pulse == "big":
            pulse *= size
        elif self.kind_of_pulse == "medium":
            pulse *= med_size


        idle = self.state.idle_for(now)
        show_fallback = self.cur is None or (idle is not None and idle > float(o["idle_seconds"]))
        if show_fallback:
            a, b, xf, drift = self.fallback, self.black, 1.0, 0.6
            if a is not self.black:
                a.update(dt, 1.0)  # a live fallback (the Julia set) keeps moving
        else:
            xf = min(1.0, (now - self.xfade_t0) / max(1e-3, self.fade_len))
            if xf >= 1.0 and self.prev is not None:
                self.prev.release()
                self.prev = None
            a, b, drift = self.cur, self.prev or self.black, self.cc("drift")
            rate = 1.0
            if a.item is not None and a.item.bpm:
                rate = self.state.bpm / float(a.item.bpm)
            a.update(dt, rate)
            if b is not self.black:
                b.update(dt, 1.0)

        k = self.cc("kaleido")
        p = self.prog
        a.tex.use(0)
        b.tex.use(1)
        self.out_tex[1 - self.ping].use(2)
        self.blackout_hits(now)
        fade_s = max(0.01, float(o["blackout_fade_beats"]) * 60.0 / max(self.state.bpm, 1.0))
        for unit, (which, layer) in ((3, ("cur", a)), (4, ("prev", b))):
            mask = getattr(layer, "mask", None)
            (mask or self.no_mask).use(unit)
            set_u(p, "mask_" + which, unit)
            bl = getattr(layer, "blackout", None)
            set_u(p, "fill_" + which, getattr(layer, "fill", (0.0, 0.0, 0.0)))
            if mask is None or bl is None or bl[0] == 0:
                set_u(p, "black_" + which, (0.0, 0.0, 1.0))
            else:  # each hit darkens the next cell, with a quick fade
                set_u(p, "black_" + which, (bl[0] - 1 + min(1.0, (now - bl[1]) / fade_s), float(bl[2]), float(bl[3])))
        set_u(p, "tex_cur", 0)
        set_u(p, "tex_prev", 1)
        set_u(p, "tex_fb", 2)
        for which, layer in (("cur", a), ("prev", b)):
            if type(layer) is Layer and layer.item is not None and \
                    turns_from_start(layer.item.path, o["dance"]):   # dancing: flips on the beat
                layer.mirrored = dance_flipped(self.beat_clock, float(o["dance_beats"]))
            m, at = layer.fit(self.aspect), (0.5, 0.5)
            eyes = getattr(layer, "eyes", None)
            if eyes is not None:  # the eye zoom: in, hold, then a little back out at the end
                box, start, beats = eyes
                m, at = eye_view(m, box, eye_arc((self.beat_clock - start) / max(beats, 1e-6)))
            set_u(p, "fit_" + which, m)
            set_u(p, "at_" + which, at)
            if which == "cur":
                view_m, view_at = m, at
        set_u(p, "gain_cur", a.gain)
        set_u(p, "gain_prev", b.gain)
        set_u(p, "xfade", xf)
        base = 1.0 + 0.08 * drift if a.mode == "cover" else 1.0  # cover needs a margin so drift never shows an edge
        zoom_now = base * (1.0 + pulse * self.cc("zoom") * 0.075)  # normal pulse: subtle
        set_u(p, "zoom", zoom_now)
        set_u(p, "hue", self.cc("hue"))
        # color mirroring: the true hue pair travels once round every mirror_bars (0 = hold still,
        # so the true_angle knob alone aims it)
        bars = float(o["mirror_bars"])
        flip = float(o["mirror_flip_bars"]) * 4.0
        if flip > 0:
            if self.mirror_flip_at is None:
                self.mirror_flip_at = self.beat_clock + flip
            elif self.beat_clock >= self.mirror_flip_at:
                self.mirror_dir = -self.mirror_dir
                self.mirror_flip_at += flip
        self.mirror_beats += self.mirror_dir * dt * self.state.bpm / 60.0
        self.beat_clock += dt * self.state.bpm / 60.0
        if self.shuffle is not None and self.shuffle.active:
            pick = self.shuffle.update(self.beat_clock, self.state.bpm)
            if pick:
                self.show_pick(pick, now)
        travel = self.mirror_beats / (bars * 4.0) if bars > 0 else 0.0
        set_u(p, "mirror_amount", self.cc("mirror"))
        hold, fade = float(o["original_bars"]), float(o["original_fade_bars"])
        for name, layer in (("turn_cur", a), ("turn_prev", b)):
            born = getattr(layer, "born", None)
            set_u(p, name, turn_in(None if born is None else self.beat_clock - born, hold, fade))
        set_u(p, "mirror_cur", 1.0 if a.follows_mirror else 0.0)
        set_u(p, "mirror_prev", 1.0 if b.follows_mirror else 0.0)
        set_u(p, "colorize_cur", 1.0 if a.colorize else 0.0)
        set_u(p, "colorize_prev", 1.0 if b.colorize else 0.0)
        set_u(p, "col_hue", float(o["colorize_hue"]))
        set_u(p, "col_span", float(o["colorize_span"]))
        set_u(p, "col_sat", float(o["colorize_saturation"]))
        set_u(p, "col_low", float(o["colorize_low"]))
        set_u(p, "col_high", float(o["colorize_high"]))
        set_u(p, "keep_white", float(o["keep_white"]))
        set_u(p, "mirror_angle", (travel + self.cc("true_angle")) % 1.0)
        set_u(p, "kaleido", 0.0 if k < 0.05 else 2.0 + round(k * 10))
        set_u(p, "feedback", self.cc("feedback"))
        set_u(p, "rgb_split", self.cc("rgb_split") + self.cc("shimmer") * decay(now, hat, 0.05))
        set_u(p, "brightness", self.cc("brightness"))
        set_u(p, "drift", drift)
        set_u(p, "time", t_show)
        self.view = (a, view_m, view_at, zoom_now, drift, t_show)

        fbo = self.fbos[self.ping]
        fbo.use()
        self.vao.render(moderngl.TRIANGLE_STRIP)

        # letterbox the fixed frame into whatever window or screen we have
        ww, wh = pygame.display.get_window_size()
        self.ctx.screen.use()
        self.ctx.screen.viewport = (0, 0, ww, wh)
        self.ctx.screen.clear(0, 0, 0, 1)
        if ww / wh > self.aspect:
            vw, vh = round(wh * self.aspect), wh
        else:
            vw, vh = ww, round(ww / self.aspect)
        self.ctx.screen.viewport = ((ww - vw) // 2, (wh - vh) // 2, vw, vh)
        self.letterbox = ((ww - vw) // 2, (wh - vh) // 2, vw, vh)
        self.out_tex[self.ping].use(0)
        set_u(self.blit, "tex", 0)
        self.blit_vao.render(moderngl.TRIANGLE_STRIP)
        pygame.display.flip()
        self.ping = 1 - self.ping

    # ---- marking eyes by hand: E, click the left eye, click the right eye ----
    def start_marking(self):
        if self.marking is not None:
            self.end_marking()
            print("eyes: marking cancelled")
            return
        layer = self.cur
        if type(layer) is not Layer or layer.item is None or layer.item.path is None or self.eyes is None:
            print("eyes: put a picture from the shuffle on screen first, then press E")
            return
        self.marking = []
        pygame.mouse.set_visible(True)  # even full screen, while marking
        print(f"eyes: click the left eye, then the right eye of {layer.item.path.name} "
              "(E again cancels, Backspace marks it as having no eyes)")

    def end_marking(self):
        self.marking = None
        pygame.mouse.set_visible(getattr(self, "mouse_default", True))

    def screen_to_picture(self, pos):
        """A click in the window as (x, y) fractions of the current picture, y down from the top."""
        if self.view is None or getattr(self, "letterbox", None) is None:
            return None
        layer, m, at, zoom, drift, t = self.view
        ox, oy, vw, vh = self.letterbox
        u, v = (pos[0] - ox) / vw, 1.0 - (pos[1] - oy) / vh
        px = (u - 0.5) / zoom + drift * 0.03 * math.sin(t * 0.11)
        py = (v - 0.5) / zoom + drift * 0.03 * math.cos(t * 0.07)
        tx = m[0] * px + m[2] * py + at[0]
        ty = m[1] * px + m[3] * py + at[1]
        return tx, 1.0 - ty

    def mark_click(self, pos):
        layer = self.cur
        pt = self.screen_to_picture(pos)
        if pt is None or self.view[0] is not layer:
            return
        self.marking.append(pt)
        if len(self.marking) < 2:
            print("eyes: now the right eye")
            return
        box = box_from_clicks(*self.marking, *layer.size)
        self.end_marking()
        self.eyes.set(layer.item.path, box)
        layer.eyes = (box, self.beat_clock, 24.0)  # show it: in over about 4 bars, then back out a little
        print(f"eyes: saved for {layer.item.path.name}; it can now zoom in when the shuffle picks it")

    def mark_none(self):
        layer = self.cur
        self.end_marking()
        self.eyes.set(layer.item.path, None)
        layer.eyes = None
        print(f"eyes: {layer.item.path.name} marked as having no eyes")

    def keys(self, e, now):
        if self.marking is not None and e.key == pygame.K_BACKSPACE:
            self.mark_none()
        elif e.key == pygame.K_e:
            self.start_marking()
        elif e.key == pygame.K_SPACE:
            self.state.poke("kick")
        elif e.key == pygame.K_n:
            self.shuffle_next(now)
        elif e.key == pygame.K_x:
            self.shuffle_never_again(now)
        elif pygame.K_1 <= e.key <= pygame.K_9 and self.song:
            notes = sorted(self.song.items)
            i = e.key - pygame.K_1
            if i < len(notes):
                self.trigger(self.song.items[notes[i]], 1.0, now)

    def run(self):
        clock = pygame.time.Clock()
        t0 = prev = time.monotonic()
        next_caption = 0.0
        fps = int(self.show.output["fps"])
        while True:
            now = time.monotonic()
            for e in pygame.event.get():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return
                if e.type == pygame.KEYDOWN:
                    self.keys(e, now)
                if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1 and self.marking is not None:
                    self.mark_click(e.pos)
            self.conn.poll(now)
            for ev in self.state.drain_events():
                self.handle(ev, now)
            dt, prev = now - prev, now
            self.frame(now, dt, now - t0)
            if now >= next_caption:
                next_caption = now + 0.5
                port = self.conn.name or "no MIDI"
                song = self.song.name if self.song else "-"
                pygame.display.set_caption(
                    f"{song} | {self.state.bpm:.1f} bpm | {'RUN' if self.state.running else 'stop'}"
                    f" | {port} | {clock.get_fps():.0f} fps | {self.showing}"
                    + (" | click the eyes" if self.marking is not None else ""))
            clock.tick(fps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("show", nargs="?", help="show file (TOML)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--display", type=int, help="screen index for fullscreen (projector is usually 1)")
    ap.add_argument("--list-ports", action="store_true", help="list MIDI inputs and exit")
    args = ap.parse_args()
    if args.list_ports:
        for i, name in enumerate(rtmidi.MidiIn().get_ports()):
            print(i, name)
        return
    if not args.show:
        ap.error("show file required")
    show = load_show(args.show)
    for w in show.warnings:
        print("warning:", w, file=sys.stderr)
    app = Show(show, fullscreen=True if args.fullscreen else None, display=args.display)
    try:
        app.run()
    finally:
        app.clip_pool.shutdown()
        if app.shuffle is not None:
            app.shuffle.stop()
            app.shuffle.close()
        pygame.quit()


if __name__ == "__main__":
    main()
