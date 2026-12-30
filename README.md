# Single-frame 3D Gaussian Splatting

Turns one photo of a person into a static 3D Gaussian splat (.ply), locally, through a  web app where you monitor every step.
```
photo ─► cut-out ─► main orbit ─► splat ─► extra orbits ─► better splat
         BiRefNet   MiniMax H3    COLMAP   MiniMax H3        │
                    + ORB360      + Brush  + CrossView       │
                                    ▲      + Turbo Fusion    │
                                    └────── next round ◄─────┘
```

A video model films a full turn around the person, and a first splat is trained on it. That splat is then filmed from other camera heights, and those rough films guide the video model to new, clean turns. A new splat is trained on all of them, and it can guide even steeper heights. The sides the photo doesn't show are invented, so expect a believable person, not a measurement.

## 1. Usage

1. **Photo.** Drop in a photo: one person, bust or full body, sharp, evenly lit. Crop it if needed, then compare the cut-out with the original. *Correct by hand* paints missing parts back or erases leftovers. Add space at the sides if an elbow or long hair could leave the picture as the person turns. Then approve it.
2. **Main orbit.** Generate, watch, and use *Inspect frames* to go through it one by one. Generate variations until face, hands and back look right: every later step copies its mistakes. The camera check should report about 124 of 124 frames and a turn of about 360°.
3. **First splat.** In the *Splat* tab, train one from the main orbit alone. It looks rough from above and below, which is fine: it only has to show the video model where everything is.
4. **Extra orbits.** Choose that splat under *Guided by* and pick camera heights by clicking the arc. +30° and −30° are a good first step; train a new splat with them and it can guide +60° and −60°. The page suggests the next step, but any height up to ±80° is allowed. *Preview the guide* shows in under a minute what the video model will start from. Mark each result *Good* or *Reject*; *Show its guide* compares it with the splat it came from.
   - *Sharp* (about 1 megapixel, 3 seconds) gives the splat the most detail. *More views* (about 0.4 megapixel, 5 seconds) has more but smaller frames.
   - *Guided by: the main orbit's video* is the older method. It needs no splat, but is slower, smaller, and reliable only from −20° to +30°.
   - *Or run everything automatically* queues all rounds at once, with heights you choose. Nobody checks the orbits in between, so look at the main orbit closely first.
5. **Splat.** Tick the orbits to use and train. You can come back later, add orbits, and train again: each splat is a separate version. View it in the page or download the `.ply`.
6. **Files.** Shows what takes up space. Delete working files, single items, or everything except the splats.

Each photo is a project. The pencil and bin next to its name in the left column rename it or delete it completely.

A few bad frames don't ruin an orbit: leave them out in *Inspect frames*.

| Step (RTX 3060 Ti 8 GB, 16 GB RAM) | Time |
|---|---|
| Cut-out | under 1 min |
| Main orbit, 640×1216 | 11 min + about 3 min camera check |
| Extra orbit guided by a splat, 768×1312, 73 frames | 10 min |
| Extra orbit from the main orbit's video, 512×960, 4 steps / 8 steps | 19 min / 31 min |
| Splat from 1 / 3 / 5 orbits | 4 / 7 / 8 min |

The page learns the times of your machine and uses them for its estimates.

## 2. Installation

**Requirements**

- Linux with systemd (made on Ubuntu 24.04, Python 3.12). Windows and macOS won't work as is.
- NVIDIA graphics card with 8 GB or more and a recent driver (580 here).
- 16 GB RAM **and at least 12 GB of swap**. The models don't fit in 16 GB alone. Check with `free -h`.
- About 60 GB of free disk space, plus roughly 0.1 GB per orbit. An SSD matters a lot.
- `sudo apt install git curl python3-venv xz-utils`

**Steps**

```bash
# copy this folder over (you can leave out ComfyUI/, venv/ and tools/), then inside it:
./setup.sh          # about 58 GB in total; safe to stop and re-run
./start.sh
```

`setup.sh` installs fixed versions of ComfyUI, the CrossViewWarp node and Brush, and checks downloaded models against their published checksums. Your photos and results are in the `projects/` folder.

## 3. Running it

```bash
./start.sh          # opens http://localhost:8200
```

## 4. What is where

| Path | What |
|---|---|
| `app.py` | Web server, job queue, project files |
| `jobs.py` | Runs one job as a separate process, so it can be cancelled |
| `orbit.py`, `crossview.py`, `guided.py` | ComfyUI workflows for the main orbit, and for extra orbits made from its video or guided by a splat |
| `render.py` | Films a splat from any camera height, to guide a new orbit |
| `splat.py` | Masks, camera positions, training, quality score |
| `web/` | The page. `web/vendor/` holds three.js and Spark (splat viewer), so it works offline |
| `prompts/` | Instructions for the video model; the page uses `orbit_grey_person.txt` |
| `start_comfy.sh` | Restarts ComfyUI with a memory limit; the page calls it |
| `refine.py` | Unfinished experiment (redrawing a main orbit from a splat). Not used by the page |
| `projects/<name>/` | Photo, `orbits/`, `splats/`, `project.json` |
| `ComfyUI/`, `venv/`, `tools/` | Installed by `setup.sh` |

`orbit.py`, `crossview.py` and `splat.py` also work from the command line (`--help`, with `env -u PYTHONPATH venv/bin/python`). The first two, and masking, need ComfyUI running: `./start_comfy.sh`.


## 5. Licences

For private, non-commercial use. MiniMax H3 has its own community licence, which excludes some regions (among them the EU, UK, US and South Korea) and also covers the add-on models built on it. Read it before using this elsewhere or sharing results. ComfyUI, Brush, COLMAP, three.js and Spark have their own open-source licences.
