#!/usr/bin/env bash
# Runs the visuals with one harmless macOS notice filtered out of their messages.
#
# OpenCV's video library and pygame each bring a copy of SDL, so macOS prints
# "Class SDL... is implemented in both ..." for each of about fifteen classes at start.
# Only pygame's copy opens windows; OpenCV's is never used. Everything else, and the
# program's exit status (which run_show.sh uses to restart after a crash), passes through.
"$@" 2> >(grep --line-buffered -v 'is implemented in both .*libSDL2' >&2)
status=$?
sleep 0.1   # let the last messages through the filter
exit $status
