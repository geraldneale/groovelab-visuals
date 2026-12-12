#!/bin/sh
# install.sh: install the Groovelab visuals commands on macOS or Linux.
#
# The repo is private, so it runs from a clone (see README):
#   sh install.sh            show machine: the visuals plus groove-sync
#   sh install.sh --light    the iMac: review and staging only, no graphics libraries
#   sh install.sh --uninstall
# groove-update gets the latest code and runs this again: from GitHub where git works
# (and then leaves a copy on the server), from the server where it doesn't.

set -eu

SRC="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${GROOVE_HOME:-$HOME/.local/share/groovelab-visuals}"
BIN_DIR="${GROOVE_BIN:-$HOME/.local/bin}"
VENV="$DATA_DIR/venv"

FULL="groove-show groove-visuals groove-fake-mpc groove-test"
COMMON="groove-stage groove-review groove-sync groove-media groove-update groove-save"

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
    for c in $FULL $COMMON; do rm -f "$BIN_DIR/$c"; done
    rm -rf "$DATA_DIR"
    say "Groovelab visuals commands removed. The repo folder and show files are left alone."
    exit 0
fi

LIGHT=0
[ "${1:-}" = "--light" ] && LIGHT=1
[ -f "$DATA_DIR/light" ] && [ "${1:-}" != "--full" ] && LIGHT=1   # groove-update keeps the choice

case "$(uname -s)" in
    Darwin|Linux) ;;
    *) die "macOS and Linux only" ;;
esac
[ -f "$SRC/media/groove_media.py" ] || die "run this from the groovelab-visuals folder"

PY="$(command -v python3 || true)"
[ -n "$PY" ] || die "python3 not found"
"$PY" -c 'import sys; sys.exit(sys.version_info < (3, 9))' || die "python 3.9 or newer is required"
"$PY" -c 'import venv, ensurepip' 2>/dev/null \
    || die "python venv support missing (Debian/Ubuntu: sudo apt install python3-venv)"
command -v rsync >/dev/null 2>&1 || say "note: rsync is missing; groove-sync needs it (Ubuntu: sudo apt install rsync)"

mkdir -p "$DATA_DIR" "$BIN_DIR"
[ -x "$VENV/bin/python" ] || "$PY" -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip || true
if [ "$LIGHT" = 1 ]; then
    say "Installing the light set (review and staging)"
    "$VENV/bin/python" -m pip install -q --only-binary=:all: pygame
    touch "$DATA_DIR/light"
else
    say "Installing the visuals and their libraries"
    # requirements.txt asks for the headless OpenCV. If an older install left the full
    # opencv-python, clear both out (they share one cv2 folder) and start clean.
    if "$VENV/bin/python" -m pip show opencv-python >/dev/null 2>&1; then
        say "Replacing OpenCV with the headless version"
        "$VENV/bin/python" -m pip uninstall -y -q opencv-python opencv-python-headless >/dev/null 2>&1 || true
        rm -rf "${VENV:?}"/lib/python*/site-packages/cv2
    fi
    # Ready-made packages only: building from source needs a compiler (on a Mac, Apple's
    # 20 GB developer tools). pip picks the newest version that has one for this machine.
    "$VENV/bin/python" -m pip install -q --only-binary=:all: -r "$SRC/visuals/requirements.txt"
    rm -f "$DATA_DIR/light"
fi

PYV="$VENV/bin/python"
wrap() {  # wrap NAME BODY
    printf '#!/bin/sh\n# made by groovelab-visuals install.sh\n%s\n' "$2" > "$BIN_DIR/$1"
    chmod +x "$BIN_DIR/$1"
}
MEDIA="\"$PYV\" \"$SRC/media/groove_media.py\""
wrap groove-stage  "exec $MEDIA stage \"\$@\""
wrap groove-review "exec $MEDIA review \"\$@\""
wrap groove-sync   "exec $MEDIA sync \"\$@\""
wrap groove-media  "exec $MEDIA \"\$@\""
wrap groove-update "exec $MEDIA update \"\$@\""
wrap groove-save   "exec $MEDIA save \"\$@\""

for c in $FULL; do rm -f "$BIN_DIR/$c"; done
if [ "$LIGHT" = 0 ]; then
    SHOWDIR="\$($MEDIA showpath)"
    wrap groove-show "export PATH=\"$VENV/bin:\$PATH\" GROOVE_SHOW_FILE=\"$SHOWDIR/show.toml\"; exec \"$SRC/visuals/run_show.sh\" \"\$@\""
    wrap groove-visuals "cd \"$SRC/visuals\" && exec ./quiet_sdl.sh \"$PYV\" vis_render.py \"$SHOWDIR/show.toml\" \"\$@\""
    wrap groove-fake-mpc "cd \"$SRC/visuals\" && exec \"$PYV\" fake_mpc.py \"\$@\""
    wrap groove-test "cd \"$SRC/visuals\" && \"$PYV\" -m unittest test_vis && cd \"$SRC/media\" && exec \"$PYV\" -m unittest test_media"
fi

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) say "Add $BIN_DIR to your PATH (zsh: echo 'export PATH=\"\$HOME/.local/bin:\$PATH\"' >> ~/.zshrc, then open a new terminal)" ;;
esac
if [ "$LIGHT" = 1 ]; then
    say "Done: groove-review, groove-stage, groove-media, groove-sync, groove-update"
else
    say "Done: groove-sync, then groove-visuals (window) or groove-show (projector). groove-update for new code."
fi
