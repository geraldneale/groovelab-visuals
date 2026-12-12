# Groovelab visuals

Private. The MIDI driven visuals for the Groovelab26 live show, and the tools that keep
their pictures and video clips on the DigitalOcean server instead of on GitHub.

    visuals/     the show app (how it works: visuals/README.md)
    media/       the media store tools: stage, review, sync
    show/        the show folder: show.toml here; art/ and clips/ come from the server
    media.toml   where the server is
    install.sh   installs the groove- commands

## How the pictures move

    any machine ── groove-stage ──> server staging/
                                         │
    iMac ──────── groove-review ─────────┤  previews only; approve, rename or reject
                                         ▼
                                   server approved/art, approved/clips
                                         │
    show machine ── groove-sync ─────────┘  before each gig, only what changed

Full size files live on the server. The iMac sees small previews and never keeps the
files. A show machine keeps its own copy in its show folder so the show runs with no
internet at the venue.

## How new code moves

    GitHub ── groove-update on the iMac ──> server code/ ── groove-update on the MacBook

The iMac masters: whatever it last updated to and you checked there is what the show
machine gets. Before a gig on the show machine: `groove-update`, then `groove-sync`.

## Commands

| Command | What it does |
|---|---|
| `groove-stage FILE...` | Send pictures or videos to the server for review |
| `groove-review` | On the iMac: a window with each staged file's preview. A approve, R rename and approve, X reject, S skip, U undo, Q quit |
| `groove-sync` | Copy the approved library into this machine's show folder (and refresh its working copy of the show). `--clean` moves aside files that left the library |
| `groove-save "message"` | On the iMac: put the show (show.toml, eye markings, never-again list) into GitHub for every machine |
| `groove-media status` | What's waiting, what's in the library, free space |
| `groove-media setup` | Make the server's folders and check for ffmpeg |
| `groove-media show-folder PATH` | Set where this machine keeps its show (show.toml, art, clips); with no PATH, says where it is now |
| `groove-media seed FOLDER` | One time: put an existing library straight into approved, no review |
| `groove-visuals` | The visuals in a window (rehearsal) |
| `groove-show` | The visuals fullscreen on the projector, restarting if they crash |
| `groove-fake-mpc` | A pretend MPC for rehearsing without the band |
| `groove-update` | Get the newest code and reinstall. On a machine with git (the iMac) it comes from GitHub, and a copy is left on the server; on one without (the 2015 MacBook Pro) it comes from that copy. Ends by saying which version is installed |
| `groove-media machine width=1280 height=720 fps=30` | Settings for this machine only, winning over show.toml: a slower laptop renders smaller and the picture is scaled up to the projector. `clear` removes them; with nothing after it, shows them. Keys: width, height, fps, display, fullscreen, preview_width, offset_ms |
| `groove-media version` | Which version of the code this machine has |
| `groove-test` | Run the tests |

Approved names are tidied: lower case, underscores for spaces. Names matter, because
show.toml picks pieces by how their names start (`lozenge_`, `psmith1`, `pads_`).
Rejected files wait on the server in `rejected/` for 30 days, then are deleted.

## The show is kept in GitHub too

The show itself lives in the repo's `show/` folder: `show.toml`, the eye markings
(`eyes.json`, E key) and the never-again list (`never.json`, X key). Every machine gets
them with `groove-update`, like the code. The visuals use a working copy in each
machine's show folder, next to the pictures.

* Change settings by editing the working copy (`$(groove-media showpath)/show.toml`).
* On the iMac, `groove-save "what changed"` puts the show into GitHub; every other
  machine gets it with its next `groove-update`.
* A working copy that has changes not yet saved is never overwritten. If the show
  changed both in GitHub and on this machine, GitHub's version is used and this
  machine's is kept beside it as `show.toml.before-update-<date>`.
* On the MacBook (no git) changes stay on that machine until made on the iMac too.

Play counts stay on each machine.

## Server, once

The store is `~/groovelab-media` on the server (media.toml). It needs ffmpeg for
previews; nothing else is installed there, since each command sends its server half
over ssh.

    ssh gneale@138.197.139.163 sudo apt install -y ffmpeg
    groove-media setup

## A new machine

1. An ssh key that reaches the server and GitHub. If `ls ~/.ssh/id_ed25519.pub` shows nothing,
   make one: `ssh-keygen -t ed25519` (Enter through the questions). Then:
   * server: `ssh-copy-id gneale@138.197.139.163`
   * GitHub: `cat ~/.ssh/id_ed25519.pub`, paste it at github.com/settings/keys (New SSH key)
2. Get the code and install:

       cd ~ && git clone git@github.com:geraldneale/groovelab-visuals.git
       cd ~/groovelab-visuals && sh install.sh            # show machine
       cd ~/groovelab-visuals && sh install.sh --light    # the iMac: review and staging only

3. Show machines: if the show should live somewhere other than `show/` in the repo (an
   external drive, say), `groove-media show-folder "/Volumes/Drive/groovelab-show"` once.
   Then `groove-sync`, and `groove-visuals` to check. groove-sync stops if that drive
   isn't plugged in.

Later updates on any machine: `groove-update`. A machine without working git (a Mac
without Apple's developer tools) can get its first copy from a machine that has it:
`scp -r gneale@IMAC:groovelab-visuals ~/`, then `sh install.sh`; after that,
groove-update works there too.

Keep the show folder out of iCloud, Dropbox and the like, or the pictures will copy
themselves onto every machine signed in to it, the iMac included.
