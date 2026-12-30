"""Turn finished orbit runs into a 3D Gaussian splat: masks -> camera positions (COLMAP) -> training (Brush).

splat.py <name> <orbit run> [<orbit run> ...]   (runs are folders inside projects/)
"""
import argparse, json, os, pty, re, select, shutil, subprocess, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pycolmap
from PIL import Image

from orbit import ROOT, call

OUT = ROOT / "projects"
THREADS = max(2, (os.cpu_count() or 4) - 2)


def make_masks(run, server):
    if (OUT / run / "mask_00001_.png").exists():
        return
    n = lambda cls, **inputs: {"class_type": cls, "inputs": inputs}
    wf = {
        "video": n("LoadVideo", file=f"{run}/orbit_00001_.mp4 [output]"),
        "parts": n("GetVideoComponents", video=["video", 0]),
        "bg": n("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors"),
        "mask": n("RemoveBackground", bg_removal_model=["bg", 0], image=["parts", 0]),
        "img": n("MaskToImage", mask=["mask", 0]),
        "save": n("SaveImage", images=["img", 0], filename_prefix=f"{run}/mask"),
    }
    pid = call(server + "/api/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())})["prompt_id"]
    while not (h := call(f"{server}/api/history/{pid}")):
        time.sleep(2)
    if h[pid]["status"]["status_str"] != "success":
        raise SystemExit(f"Masking failed: {h[pid]['status']['messages'][-1]}")


def frame_number(name):
    return int(name.rsplit("frame_", 1)[1].split("_")[0])


def build_images(runs, work, skip={}):
    """RGBA frames for training, plus eroded masks so COLMAP ignores backdrop and outline.

    runs: {folder name in the dataset: folder of finished frames}; skip: {folder name: frame numbers to leave out}
    """
    import cv2
    if not isinstance(runs, dict):
        runs = {r: OUT / r for r in runs}
    for run, src in runs.items():
        (work / "images" / run).mkdir(parents=True)
        (work / "colmap_masks" / run).mkdir(parents=True)
        frames = sorted(src.glob("frame_*.png"))
        masks = sorted(src.glob("mask_*.png"))

        def one(f, m):
            rgb, mask = np.array(Image.open(f).convert("RGB")), np.array(Image.open(m).convert("L"))
            name = f"{Path(run).name}_{f.name}"  # Brush names its test images after the file only, so make it unique
            Image.fromarray(np.dstack([rgb, mask])).save(work / "images" / run / name, compress_level=1)
            inner = cv2.erode((mask > 200).astype(np.uint8) * 255, np.ones((5, 5)))
            Image.fromarray(inner).save(work / "colmap_masks" / run / (name + ".png"))

        with ThreadPoolExecutor(THREADS) as pool:
            for job in [pool.submit(one, f, m) for f, m in zip(frames, masks, strict=True) if frame_number(f.name) not in skip.get(run, ())]:
                job.result()


def solve_cameras(work, threads, reach=10):
    db = work / "database.db"
    reader = pycolmap.ImageReaderOptions(mask_path=str(work / "colmap_masks"), camera_model="SIMPLE_PINHOLE")
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads, ext.sift.max_num_features, ext.sift.peak_threshold = threads, 4096, 0.003
    pycolmap.extract_features(db, work / "images", camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=reader, extraction_options=ext)
    match = pycolmap.FeatureMatchingOptions()
    match.num_threads = threads
    # every orbit turns in step, so frame k of one orbit only overlaps frames near k of the others (wrapping at 360 degrees)
    frames = {}
    for f in (work / "images").rglob("*.png"):
        frames.setdefault(frame_number(f.name) - 1, []).append(f"{f.parent.name}/{f.name}")
    turn = max(124, max(frames) + 1)
    pairs = {tuple(sorted((x, y))) for k in frames for d in range(reach + 1) for x in frames[k] for y in frames.get((k + d) % turn, []) if x != y}
    (work / "pairs.txt").write_text("".join(f"{x} {y}\n" for x, y in sorted(pairs)))
    pycolmap.match_image_pairs(db, matching_options=match, pairing_options=pycolmap.ImportedPairingOptions(match_list_path=work / "pairs.txt"))
    opt = pycolmap.IncrementalPipelineOptions()
    opt.num_threads = threads
    (work / "sfm").mkdir()
    models = pycolmap.incremental_mapping(db, work / "images", work / "sfm", options=opt)
    if not models:
        raise SystemExit("COLMAP could not find any camera positions")
    best = max(models.values(), key=lambda m: m.num_reg_images())
    (work / "sparse/0").mkdir(parents=True)
    best.write(work / "sparse/0")
    total = len(list((work / "images").rglob("*.png")))
    placed = {d.name: sum(im.name.startswith(d.name + "/") for im in best.images.values() if im.has_pose) for d in (work / "images").iterdir()}
    print(json.dumps({"placed_per_orbit": placed, "models": len(models), "frames_placed": best.num_reg_images(), "frames_total": total, "points": best.num_points3D(),
                      "reprojection_error_px": round(best.compute_mean_reprojection_error(), 2)}))
    return best


def orbit_geometry(rec, run):
    """Centre and axis of the circle the solved cameras of one orbit lie on, plus its images in order."""
    ims = sorted((i for i in rec.images.values() if i.name.startswith(run + "/") and i.has_pose), key=lambda i: i.name)
    C, F = np.array([i.projection_center() for i in ims]), np.array([i.viewing_direction() for i in ims])
    P = np.eye(3) - F[:, :, None] * F[:, None, :]
    centre = np.linalg.solve(P.sum(0), (P @ C[:, :, None]).sum(0))[:, 0]
    axis = np.linalg.svd(C - C.mean(0))[2][2]
    axis *= np.sign(np.sum(np.cross(C[:-1] - centre, C[1:] - centre) @ axis))  # so that positive angles follow the video
    return ims, centre, axis


def upright(ims, axis):
    """The orbit axis, pointing towards the top of the picture."""
    return axis * np.sign(sum(-(i.cam_from_world().rotation.matrix()[1] @ axis) for i in ims))


def viewer_camera(rec, main):
    ims, centre, axis = orbit_geometry(rec, main)
    cam = rec.cameras[ims[0].camera_id]
    return {"eye": ims[0].projection_center().tolist(), "target": centre.tolist(), "up": upright(ims, axis).tolist(),
            "fov": float(np.degrees(2 * np.arctan(cam.height / 2 / cam.params[0])))}


def orbit_heights(rec, main, runs):
    """Measured camera height of each orbit in degrees, seen from the main orbit's centre."""
    ims, centre, axis = orbit_geometry(rec, main)
    up, out = upright(ims, axis), {}
    for r in runs:
        v = np.array([i.projection_center() for i in rec.images.values() if i.name.startswith(r + "/") and i.has_pose]) - centre
        out[r] = round(float(np.degrees(np.arcsin(v @ up / np.linalg.norm(v, axis=1))).mean()), 1)
    return out


def held_out_psnr(work):
    """How closely the splat matches the 1-in-10 frames it never trained on, measured on the person only."""
    names, scores = {f.name: f for f in (work / "images").rglob("*.png")}, []
    for f in work.glob("eval_*/*.png"):
        if f.name in names:
            truth, got = np.array(Image.open(names[f.name])) / 255.0, np.array(Image.open(f).convert("RGB")) / 255.0
            solid = truth[..., 3] > 0.5
            if got.shape == truth[..., :3].shape and solid.any():
                scores.append(-10 * np.log10(((got - truth[..., :3] * truth[..., 3:])[solid] ** 2).mean()))
    return round(float(np.mean(scores)), 1) if scores else None


def train(work, steps, max_splats, alpha_weight=1.0, sh_degree=3, progress=None):
    """Returns the held-out PSNR. Brush only reports progress to a terminal, so give it one."""
    cmd = [ROOT / "tools/brush/brush_app", work, "--total-steps", steps, "--max-splats", max_splats, "--growth-stop-iter", steps // 2,
           "--export-every", steps, "--export-path", work, "--export-name", "splat.ply", "--eval-split-every", 10, "--eval-every", steps,
           "--eval-save-to-disk", "--match-alpha-weight", alpha_weight, "--sh-degree", sh_degree]
    master, slave = pty.openpty()
    proc = subprocess.Popen([str(c) for c in cmd], stdout=slave, stderr=slave, stdin=subprocess.DEVNULL, cwd=work, env=os.environ | {"TERM": "xterm", "COLUMNS": "200"})
    os.close(slave)
    tail, last = "", 0
    while True:
        if select.select([master], [], [], 1)[0]:
            try:
                data = os.read(master, 65536)
            except OSError:
                break
            if not data:
                break
            tail = (tail + data.decode(errors="replace"))[-6000:]
            done = re.findall(r"(\d+)/%d\b" % steps, tail)
            if progress and done and time.time() - last > 1:
                last = time.time()
                progress(int(done[-1]) / steps)
        elif proc.poll() is not None:
            break
    os.close(master)
    if proc.wait():
        raise SystemExit("Brush failed: " + re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", tail)[-800:])
    score = held_out_psnr(work)
    for d in work.glob("eval_*"):
        shutil.rmtree(d)
    return score


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("runs", nargs="+")
    p.add_argument("--steps", type=int, default=7000)
    p.add_argument("--max-splats", type=int, default=500000)
    p.add_argument("--threads", type=int, default=THREADS)
    p.add_argument("--cameras-only", action="store_true")
    p.add_argument("--server", default="http://127.0.0.1:8188")
    a = p.parse_args()
    work = ROOT / "splats" / a.name
    if work.exists():
        raise SystemExit(f"{work} already exists; choose another name")
    for r in a.runs:
        make_masks(r, a.server)
    t = time.time()
    build_images(a.runs, work)
    solve_cameras(work, a.threads)
    print(f"cameras: {time.time() - t:.0f}s")
    if not a.cameras_only:
        t = time.time()
        print(f"held-out PSNR on the person: {train(work, a.steps, a.max_splats)} dB")
        print(f"training: {time.time() - t:.0f}s -> {work / 'splat.ply'}")
