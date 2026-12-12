# Groovelab26 visuals

The MPC drives the visuals over MIDI. A Python app on the iMac (Xubuntu) renders a fixed 1920x1080 frame: in a window for rehearsal, fullscreen on the projector at the gig.

## Setup

Install from the top of the repo with `sh install.sh` (see the main README). That makes a private Python environment with the libraries in `requirements.txt` and the `groove-` commands. `groove-test` runs these tests (no hardware needed). On Xubuntu first: `sudo apt install python3-venv mesa-utils rsync`.

The show file and its `art/` and `clips/` live in the show folder (`show/` in the repo unless media.toml says otherwise); `groove-sync` fills `art/` and `clips/` from the server. The `show.toml` here in visuals/ is the documented example the tests use.

## Files

| File | What it does |
|---|---|
| vis_render.py | The show app: MIDI in, shaders, output |
| vis_core.py | MIDI parsing, clock and tempo, show file loader |
| vis_media.py | Image and video clip sources |
| vis_shuffle.py | Fills gaps with clips and art, least shown first (after SoundTrack) |
| vis_eyes.py | Finds a pair of human eyes in a picture for the eye zoom (detector files in cascades/) |
| show.toml | The show: MIDI channels, CC map, songs and their art and clips |
| fake_mpc.py | Virtual MPC for rehearsing visuals without the band |
| run_show.sh | Gig launcher: fullscreen, auto restart, no screen blanking |
| quiet_sdl.sh | Hides a harmless macOS notice about two copies of SDL (OpenCV's and pygame's) |

## How the MPC talks to it

On the visual channel (default 16):
* **Note on** selects the image or clip mapped to that note in the current song. Velocity sets its intensity. **Dancing pictures:** `dance = ["psmith1"]` under `[output]` lists file name beginnings that flip left to right on the beat, every `dance_beats` (2, every half bar), so a figure seems to step. Pieces are shown as they are: the random left to right mirror is off (`twist_chance` in `[output]`, e.g. 16 for 1 scene in 16, 0 = never, the default); add `twist = false` to an item to keep it exactly as it is. For shuffled pictures, `never_mirror = ["pads_"]` under `[output]` lists file name beginnings that are never mirrored, for pieces with writing on them.
* **Live scenes from the MIDI itself:** `type = "monitor"`, `"hex"` or `"binary"` puts one of midi-monitor's looks on the projector, drawn from the incoming MIDI on an 80 by 25 character screen like a CGA monitor: the colored message monitor (one CGA color per channel, velocity as a block bar), the raw bytes in hex, or the same bytes as zeroes and ones. They keep their true CGA colors and stay upright; add `mirror = true` or `twist = true` to an item to change that. `mirror = false` on any item keeps its true colors: no color mirroring and no hue knob.
* **No art? Live scenes instead.** A scene note with no item, or whose image or clip file is missing, gets the next live scene in turn: Mandelbrot, Julia, monitor, hex, binary. With no fallback image, the Julia set plays instead of a black screen. `generate = false` in `[output]` turns this off.
* **Shuffle, after SoundTrack:** note 60 on the visual track fills a gap, with its velocity giving the gap's length in bars. It chains video clips from `clips/` and pictures from `art/`, least shown first; anything newly dropped into either folder comes up more often at first so you can check it. Pictures stay up 16 bars and clips up to 16 (`image_bars`, `max_clip_bars`), long enough for the colors to develop; each piece plays whole bars, so changes land on bar lines. Note 61 (or N in the visuals window) skips the piece on screen with a gentle fade and doesn't count it as shown, and a skipped piece isn't offered again that night until everything else has been; X drops it for good. Play counts and the never-again list live in `shuffle.db` beside the show file. A shuffled piece keeps any settings its own show.toml entry has (faces, true colors). Settings in `[shuffle]`.
* **Eye zoom:** a shuffled picture with a pair of human eyes in it zooms 1 time in 2 for its first 3 zooms (so you see new markings work), then about 1 time in 10. Each one (with or without glasses) zooms in slowly until both eyes fill the screen over the first 70% of its time, holds, then eases back out a little at the end; those pictures stay twice as long (32 bars). `eye_chance`, `eye_first_chance` and `eye_first_times` in `[shuffle]` (eye_chance 0 = never); zoom counts are kept in `shuffle.db`. The visuals look for eyes in every picture in the background when they start and keep the answers in `eyes.json` beside the show file, so each picture is only looked at once. The window title adds "(eyes)" while it happens. Detection uses OpenCV's classic face and eye detectors; their data files are in `cascades/` (from OpenCV 4.x, Intel License Agreement in each file's header), since newer opencv-python no longer includes them. It finds real faces in photos well, but processed or painted faces (sunglasses, heavy color work) usually not, so you can mark eyes by hand: while the piece is on screen press **E**, click the left eye, then the right eye. It zooms in right away to show you, and the marking is saved in `eyes.json` and used from then on. Backspace while marking says the piece has no eyes; E again cancels.
* **Fractals:** an item can be `type = "mandelbrot"` (a tempo locked dive that floats back out and repeats) or `type = "julia"` (a shape that morphs on a loop). They're drawn live, need no file, and start fresh on each trigger. Settings are in the example show.toml. Fine detail is smoothed with several samples per pixel (`smoothing`, 1 to 4; the Mandelbrot uses 3 and colors by the log of its detail so it doesn't shimmer as it dives). If a laptop stutters, lower `smoothing` or `resolution`. The Julia set's shape and colors are slow by default (`morph_bars = 64`, `color_bars = 8`).
* **Note off** clears to black only if the item has `hold = true`; otherwise the scene stays until the next note.
* **CCs** control the effects: 1 zoom punch, 2 hue, 3 kaleidoscope, 4 feedback, 5 RGB split, 7 brightness, 8 drift, 9 hat shimmer, 10 color mirroring, 11 true angle. There is no screen flash: it was taken out for good, because full screen flashes can trigger seizures. See `[cc]` in show.toml.
* **Black and white art gets color:** a picture or clip that is essentially black and white (98% of pixels gray) is colored by lightness: it takes a hue from how light it is, with black becoming a deep color and white a light one (pure black and white can't hold color, so lightness is squeezed into `colorize_low` to `colorize_high`, 0.15 to 0.85), so geometric black and white art becomes a duotone the mirroring can turn. Automatic; `colorize = true` or `false` on an item forces it, `colorize = false` under `[output]` turns it off, and true colors pieces (`mirror = false`) are left alone. `colorize_hue`, `colorize_span` and `colorize_saturation` in `[output]` set the colors.
* **Color mirroring** (CC 10 amount, CC 11 true angle) is Bram Cohen's okhsl mirror from his color_cycling code, run on every pixel of everything on screen. Two opposite hues stay true, the ones 90 degrees from them swap, and the true pair travels round the color wheel once every `mirror_bars`, locked to tempo. Each new picture turns one way or the other at random (`mirror_random_dir`), and the turning swings back the other way every `mirror_flip_bars` (16; 0 = never), always smoothly. Lightness never changes, so pictures keep their shape. With `mirror_bars = 0` it holds still and CC 11 aims the true hues on cue. A new picture or clip opens in its original colors and holds them for `original_bars` (4), then the turning eases in over `original_fade_bars` (2); set both to 0 to turn from the start. Pictures whose own colors aren't the point can skip the hold: `turn_from_start = ["lozenge_"]` under `[output]` lists file name beginnings that start turning at once. **Blackout:** pictures listed in `blackout` (file name beginnings, e.g. `["lozenge_"]`) react to the drums: the visuals find their cells (areas of steady color between lines) and every 4th snare fills the next cell over a beat with the color of the piece's grid lines, so the cell melts into the grid (`blackout_fill`: "lines", or "opposite" for black on white pieces and white on black, "black", "white", or "background" for the picture's own background; `blackout_on`: "kick", "snare" or "hat"; `blackout_every`, `blackout_fade_beats`). Filled cells stay filled; it stops once about `blackout_share` (a third) are filled. Pieces with lines between flat areas, like a Mondrian grid, work best. Near whites keep their own look while the colors turn (`keep_white = 0.92` under `[output]`, an okhsl lightness; 0 turns it off), so white or cream paper stays white or cream instead of taking the opposite tint. The math is in vis_color.py, with a plain Python version the tests check the GPU against.
* **Program change** switches song.

Drum channel (default 10): kick gives a subtle zoom pulse; about 1 kick in 8 pulses twice as much (`medium_pulse_chance`, `medium_pulse_size`) and about 1 in 32 six times as much (`big_pulse_chance`, `big_pulse_size`); about 1 in 20 gives no punch at all, like a dropped beat: `skip_pulse_chance`, with the Mandelbrot and Julia at 1 in 10, and any item can set its own `skip_pulse_chance`; all in `[output]`, 0 turns one off), hats add shimmer.

MIDI clock gives the tempo, used for clip tempo stretch and for `pulse_source = "beat"`.

In MPC MIDI settings, enable clock out to the USB port the iMac sees.

## Rehearsing without the MPC

    groove-fake-mpc --bpm 124              # terminal 1
    groove-visuals                         # terminal 2, with port = "FakeMPC" in show.toml

Keys: 1 to 9 trigger items, Space fake kick, N next shuffle piece, X drop a shuffle piece for good, E mark the eyes on the piece on screen (then click both eyes), Esc quit. The window title shows the tempo, the MIDI port, the frame rate and the name of the file on screen (or the kind of live scene), so you can tell which picture to drop or fix.

Scene length: every scene gets `--bars` bars; give a note its own length with a colon, e.g. `--notes 39 40:32 41:32 44` keeps the Mandelbrot (40) and Julia (41) up for 32 bars. At the gig, a scene lasts as long as its note on the MPC's visual track. The fake MPC stops by itself after 500 minutes (`--minutes`, 0 = until Ctrl+C), so it can't be left running for days.

## Gig

    groove-sync                            # the latest approved art and clips
    groove-visuals --list-ports            # confirm the MPC port name
    groove-show                            # projector on display 1; DISPLAY_INDEX=0 groove-show to change

**On a Mac** (for example a 2016 MacBook Pro, Intel): install Python 3.9 or newer from python.org, then `sh install.sh`. The 2016 has only USB-C/Thunderbolt 3 ports, so bring a USB-C to HDMI adapter for the projector and a USB-C cable or adapter for the MPC. Projector is usually display 1. OpenCV stays on 4.x (5.x dropped the face and eye detector the eye zoom uses). If pip finds no prebuilt OpenCV for your macOS version, run `~/.local/share/groovelab-visuals/venv/bin/pip install "opencv-python-headless<4.11"` and then `sh install.sh` again.

On Xubuntu, before the show, turn off the Xfce compositor (Settings, Window Manager Tweaks, Compositor).

**Projector lag.** With `pulse_source = "beat"`, set `offset_ms` to a positive value (try 30 to 60) until the zoom punch lands on the kick you hear. With `pulse_source = "kick"` the app can only add delay. To get note driven scenes earlier, nudge the visual track earlier in the MPC.

## Preparing material

New pictures and clips go to the server for review, not straight into a show folder: `groove-stage file.png ...` (see the main README).

GIMP art: export PNG. Anything over 4096 px is scaled down on load. For projection, a punchier contrast and saturation pass usually helps.

Video clips: cut and transcode every frame as a keyframe, so loops and jumps are exact:

    yt-dlp -f "bv*[height<=1080]" -o "raw/%(id)s.%(ext)s" <url>
    ffmpeg -ss 00:01:23 -to 00:01:41 -i raw/<id>.webm -an \
      -vf "scale=1920:-2,fps=30" -c:v libx264 -g 1 -crf 18 -pix_fmt yuv420p clips/name.mp4

Only use footage you have the right to show publicly.

## Known gaps (next steps)

* After a Song Position jump the app doesn't know which scene should be showing until the next scene note. The fix is to read each song's visual MIDI file and look up the scene at that position.
* GIMP layer parallax, tile reveals and video masked through art are not built yet.
