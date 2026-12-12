#!/usr/bin/env bash
# Gig launcher: fullscreen on the projector, restarts within a second if the app crashes.
# Esc quits cleanly and ends the loop. Usually started with groove-show, which points
# GROOVE_SHOW_FILE at the show folder's show.toml.
cd "$(dirname "$0")"
SHOW_FILE="${GROOVE_SHOW_FILE:-show.toml}"
# no screen blanking or sleep mid set
if [ "$(uname)" = "Darwin" ]; then
  caffeinate -dis -w $$ &      # macOS: stay awake until this script ends
else
  xset s off -dpms 2>/dev/null
fi
while true; do
  ./quiet_sdl.sh python3 vis_render.py "$SHOW_FILE" --fullscreen --display "${DISPLAY_INDEX:-1}" "$@"
  [ $? -eq 0 ] && break
  echo "visuals exited, restarting" >&2
  sleep 1
done
