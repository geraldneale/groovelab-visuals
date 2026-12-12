# Working on Groovelab visuals

Gerald's private repo for the band's live visuals and their media store. Pictures and
video never go into git: they live on the DigitalOcean server (media.toml) and reach
show machines through groove-sync. Several chats may change this repo on the same day.

## Before changing anything

- Start from the current main: `git fetch origin main && git reset --hard origin/main`.
  Never copy files written earlier in a chat or a Project doc over main without checking
  what changed on main since.
- Run the tests first: `cd visuals && python3 -m unittest test_vis` and
  `cd media && python3 -m unittest test_media`.

## Making a change

- Must run on Python 3.9 on macOS and Linux. `media/groove_server.py` runs on the server's
  own python3 (Ubuntu 22.04, 3.10) with the standard library only, plus ffmpeg.
- The groove- command names in install.sh are the interface; keep them. A new command
  gets a wrapper in install.sh and a row in the README table.
- Tests are shared: add tests for your change, never replace a test file wholesale or
  delete another feature's tests. Tests use synthetic data and fixed seeds.
- Never commit pictures, video, shuffle.db or eyes.json (.gitignore covers them).
- Write help text and output in plain words for a musician.

## Before pushing

- Both test runs pass. Say which tests were skipped (ffmpeg or rsync missing).
- `sh -n install.sh` passes.
- Commit to main as Gerald:
  `git -c user.name="Gerald Neale" -c user.email="53587595+geraldneale@users.noreply.github.com" commit`
  with a message saying what changed and why, ending with the session's attribution lines.
- If the push is rejected because main moved, fetch, rebase onto origin/main, rerun the
  tests, and push again. Never force push.

## After pushing

Tell Gerald what changed and that machines update with `groove-update`.
