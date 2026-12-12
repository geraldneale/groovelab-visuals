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

## Commands

| Command | What it does |
|---|---|
| `groove-stage FILE...` | Send pictures or videos to the server for review |
| `groove-review` | On the iMac: a window with each staged file's preview. A approve, R rename and approve, X reject, S skip, U undo, Q quit |
| `groove-sync` | Copy the approved library into this machine's show folder. `--clean` moves aside files that left the library |
| `groove-media status` | What's waiting, what's in the library, free space |
| `groove-media setup` | Make the server's folders and check for ffmpeg |
| `groove-media show-folder PATH` | Set where this machine keeps its show (show.toml, art, clips); with no PATH, says where it is now |
| `groove-media seed FOLDER` | One time: put an existing library straight into approved, no review |
| `groove-visuals` | The visuals in a window (rehearsal) |
| `groove-show` | The visuals fullscreen on the projector, restarting if they crash |
| `groove-fake-mpc` | A pretend MPC for rehearsing without the band |
| `groove-update` | Get the latest code and reinstall |
| `groove-test` | Run the tests |

Approved names are tidied: lower case, underscores for spaces. Names matter, because
show.toml picks pieces by how their names start (`lozenge_`, `psmith1`, `pads_`).
Rejected files wait on the server in `rejected/` for 30 days, then are deleted.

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

Later updates on any machine: `groove-update`.

Keep the show folder out of iCloud, Dropbox and the like, or the pictures will copy
themselves onto every machine signed in to it, the iMac included.
