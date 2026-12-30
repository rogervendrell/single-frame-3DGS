# Single-frame 3D Gaussian Splatting

Turns one photo of a person into a static 3D Gaussian splat (.ply), locally, through a  web app where you monitor every step.
```
photo ─► cut-out ─► main orbit ─► extra orbits ─► splat
         BiRefNet   MiniMax H3    MiniMax H3      COLMAP (camera positions)
                    + ORB360      + CrossView     + Brush (training)
```

A video model films a full turn around the person, then repeats the turn from other camera heights. The videos become the "photos" that a normal splat is trained on. The sides the photo doesn't show are invented, so expect a believable person, not a measurement.

## 1. Usage

1. **Photo.** Drop in a photo: one person, bust or full body, sharp, evenly lit. Crop it if needed, then compare the cut-out with the original. *Correct by hand* paints missing parts back or erases leftovers. Add space at the sides if an elbow or long hair could leave the picture as the person turns. Then approve it.
2. **Main orbit.** Generate, watch, and use *Inspect frames* to go through it one by one. Generate variations until face, hands and back look right: every later step copies its mistakes. The camera check should report about 124 of 124 frames and a turn of about 360°.
3. **Extra orbits.** Pick camera heights by clicking the arc. +25° and −15° are a good start; −20° to +30° is the reliable range. *Preview* shows in about 3 minutes a shaky sketch of that angle on magenta; large magenta holes in the body are parts that would be invented. Mark each result *Good* or *Reject*.
4. **Splat.** Tick the orbits to use and train. You can come back later, add orbits, and train again: each splat is a separate version. View it in the page or download the `.ply`.
5. **Files.** Shows what takes up space. Delete working files, single items, or everything except the splats.

Each photo is a project. The pencil and bin next to its name in the left column rename it or delete it completely.

A few bad frames don't ruin an orbit: leave them out in *Inspect frames*.

| Step (RTX 3060 Ti 8 GB, 16 GB RAM) | Time |
|---|---|
| Cut-out | under 1 min |
| Main orbit, 640×1216 | 11 min + about 3 min camera check |
| Extra orbit, 512×960, 4 steps / 8 steps | 19 min / 31 min |
| Splat from 3 orbits | 13 min |

The page learns the times of your machine and uses them for its estimates.

## 2. Installation

**Requirements**

- Linux with systemd (made on Ubuntu 24.04, Python 3.12). Windows and macOS won't work as is.
- NVIDIA graphics card with 8 GB or more and a recent driver (580 here).
- 16 GB RAM **and at least 12 GB of swap**. The models don't fit in 16 GB alone. Check with `free -h`.
- About 55 GB of free disk space, plus roughly 0.1 GB per orbit. An SSD matters a lot.
- `sudo apt install git curl python3-venv xz-utils`

**Steps**

```bash
# copy this folder over (you can leave out ComfyUI/, venv/ and tools/), then inside it:
./setup.sh          # about 53 GB in total; safe to stop and re-run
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
| `orbit.py`, `crossview.py` | ComfyUI workflows for the main and extra orbits |
| `splat.py` | Masks, camera positions, training, quality score |
| `web/` | The page. `web/vendor/` holds three.js and Spark (splat viewer), so it works offline |
| `prompts/` | Instructions for the video model; the page uses `orbit_grey_person.txt` |
| `start_comfy.sh` | Restarts ComfyUI with a memory limit; the page calls it |
| `refine.py`, `render.py` | Unfinished experiment (re-filming a splat to improve it). Not used by the page |
| `projects/<name>/` | Photo, `orbits/`, `splats/`, `project.json` |
| `ComfyUI/`, `venv/`, `tools/` | Installed by `setup.sh` |

`orbit.py`, `crossview.py` and `splat.py` also work from the command line (`--help`, with `env -u PYTHONPATH venv/bin/python`). The first two, and masking, need ComfyUI running: `./start_comfy.sh`.


## 5. Licences

For private, non-commercial use. MiniMax H3 has its own community licence, which excludes some regions (among them the EU, UK, US and South Korea) and also covers the add-on models built on it. Read it before using this elsewhere or sharing results. ComfyUI, Brush, COLMAP, three.js and Spark have their own open-source licences.
