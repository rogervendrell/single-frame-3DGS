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
    Returns how many frames each full turn has, which solve_cameras needs to line the orbits up.
    """
    import cv2
    if not isinstance(runs, dict):
        runs = {r: OUT / r for r in runs}
    turns = {}
    for run, src in runs.items():
        (work / "images" / run).mkdir(parents=True)
        (work / "colmap_masks" / run).mkdir(parents=True)
        frames = sorted(src.glob("frame_*.png"))
        turns[Path(run).name] = len(frames)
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
    return turns


def image_pairs(files, turns, heights={}, reach=30, climb=45):
    """Which frames to compare. Every orbit turns in step, so only frames filmed from about the same side can overlap: at most `reach` degrees
    apart around the person, and `climb` degrees in height where the heights are known. files: "<orbit>/<name>"; turns: frames per full turn."""
    at = [(f, (frame_number(f) - 1) / max(turns.get(f.split("/")[0], 124) - 1, 1) * 360, heights.get(f.split("/")[0])) for f in sorted(files)]
    out = []
    for i, (x, ax, hx) in enumerate(at):
        for y, ay, hy in at[i + 1:]:
            if abs((ax - ay + 180) % 360 - 180) <= reach and (hx is None or hy is None or abs(hx - hy) <= climb):
                out.append((x, y))
    return out


def save_cameras(path, cameras, main=None):
    """cameras: {frame number: (R, eye)}, focal length and picture size. main: where the main orbit's cameras stood, if this orbit was planned from a splat."""
    poses, focal, width, height = cameras
    j = lambda p: {str(k): [np.asarray(R).tolist(), np.asarray(eye).tolist()] for k, (R, eye) in p.items()}
    path.write_text(json.dumps({"focal": focal, "width": width, "height": height, "poses": j(poses)} | ({"main": j(main)} if main else {})))


def orbit_cameras(rec, run):
    ims = [i for i in rec.images.values() if i.name.startswith(run + "/") and i.has_pose]
    cam = rec.cameras[ims[0].camera_id]
    return {frame_number(i.name): (i.cam_from_world().rotation.matrix(), i.projection_center()) for i in ims}, float(cam.params[0]), cam.width, cam.height


def known_cameras(orbits, main):
    """What is known beforehand: the main orbit was measured on its own, and a guided orbit follows the path its splat was filmed along.
    orbits: {name: folder}. Returns {name: ({frame: (R, eye)}, focal, width)} in the main orbit's space, or {} if the main orbit has no measurement."""
    files = {o: json.loads((d / "cameras.json").read_text()) for o, d in orbits.items() if (d / "cameras.json").exists()}
    if main not in files:
        return {}
    read = lambda p: {int(k): (np.array(R), np.array(eye)) for k, (R, eye) in p.items()}
    home, out = read(files[main]["poses"]), {}
    for o, f in files.items():
        poses = read(f["poses"])
        if o != main:  # that splat had its own scale and orientation: line up the main orbit's cameras, which both know
            same = [k for k in read(f["main"]) if k in home]
            A, B = (np.array([p[k][1] for k in same]) for p in (read(f["main"]), home))
            a, b = A - A.mean(0), B - B.mean(0)
            U, S, Vt = np.linalg.svd(b.T @ a)
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            turn, scale = U @ D @ Vt, (S * np.diag(D)).sum() / (a ** 2).sum()
            poses = {k: (R @ turn.T, scale * turn @ (eye - A.mean(0)) + B.mean(0)) for k, (R, eye) in poses.items()}
        out[o] = (poses, f["focal"], f["width"])
    return out


def refine_known(work, known, threads):
    """Start from the known cameras and only adjust them to the pictures, instead of discovering everything from scratch."""
    db = pycolmap.Database.open(work / "database.db")
    cams, images = {c.camera_id: c for c in db.read_all_cameras()}, db.read_all_images()
    db.close()
    rec, added = pycolmap.Reconstruction(), set()
    for im in images:
        orbit, frame = im.name.split("/")[0], frame_number(im.name)
        if orbit not in known or frame not in known[orbit][0]:
            continue
        poses, focal, width = known[orbit]
        if im.camera_id not in added:
            cam = cams[im.camera_id]
            p = cam.params
            p[0] = focal * cam.width / width
            cam.params = p
            rec.add_camera_with_trivial_rig(cam)
            added.add(im.camera_id)
        R, eye = poses[frame]
        rec.add_image_with_trivial_frame(pycolmap.Image(name=im.name, camera_id=im.camera_id, image_id=im.image_id), pycolmap.Rigid3d(pycolmap.Rotation3d(R), -R @ eye))
    out = work / "known"
    out.mkdir()
    opt, ba = pycolmap.IncrementalPipelineOptions(), pycolmap.BundleAdjustmentOptions()
    opt.num_threads = threads
    ba.ceres.loss_function_type, ba.print_summary = pycolmap.LossFunctionType.SOFT_L1, False
    for _ in range(3):  # better cameras confirm more points, and more points give better cameras
        rec = pycolmap.triangulate_points(rec, work / "database.db", work / "images", out, clear_points=True, options=opt)
        pycolmap.bundle_adjustment(rec, ba)
    rec = pycolmap.triangulate_points(rec, work / "database.db", work / "images", out, clear_points=True, options=opt)
    for im in list(rec.images.values()):  # a picture that shares almost nothing with the others doesn't show the same person
        if im.has_pose and im.num_points3D < 30:
            rec.deregister_frame(im.frame_id)
    rec.write(out)
    return rec


def solve_cameras(work, threads, turns={}, heights={}, known={}):
    db = work / "database.db"
    reader = pycolmap.ImageReaderOptions(mask_path=str(work / "colmap_masks"), camera_model="SIMPLE_PINHOLE")
    ext = pycolmap.FeatureExtractionOptions()
    ext.num_threads, ext.sift.max_num_features, ext.sift.peak_threshold = threads, 4096, 0.003
    pycolmap.extract_features(db, work / "images", camera_mode=pycolmap.CameraMode.PER_FOLDER, reader_options=reader, extraction_options=ext)
    match = pycolmap.FeatureMatchingOptions()
    match.num_threads = threads
    pairs = image_pairs([f"{f.parent.name}/{f.name}" for f in (work / "images").rglob("*.png")], turns, heights)
    (work / "pairs.txt").write_text("".join(f"{x} {y}\n" for x, y in pairs))
    pycolmap.match_image_pairs(db, matching_options=match, pairing_options=pycolmap.ImportedPairingOptions(match_list_path=work / "pairs.txt"))
    opt = pycolmap.IncrementalPipelineOptions()
    opt.num_threads = threads
    (work / "sfm").mkdir()
    best = refine_known(work, known, threads) if known else None
    if best is None or set(turns) - set(known):  # orbits without known cameras are added to the known ones
        total, tries = len(list((work / "images").rglob("*.png"))), []
        for seed in range(3):  # it starts from a random pair and now and then gets stuck on a bad one; another start usually works
            opt.random_seed = opt.mapper.random_seed = seed
            (work / "sfm" / str(seed)).mkdir()
            tries += pycolmap.incremental_mapping(db, work / "images", work / "sfm" / str(seed), options=opt, input_path=work / "known" if best else "").values()
            if any(m.num_reg_images() >= 0.95 * total and m.num_points3D() > 60 * total for m in tries):
                break
        if not tries:
            raise SystemExit("COLMAP could not find any camera positions")
        best = max(tries, key=lambda m: (round(m.num_reg_images() / total, 1), m.num_points3D()))
    (work / "sparse/0").mkdir(parents=True)
    best.write(work / "sparse/0")
    total = len(list((work / "images").rglob("*.png")))
    placed = {d.name: sum(im.name.startswith(d.name + "/") for im in best.images.values() if im.has_pose) for d in (work / "images").iterdir()}
    print(json.dumps({"placed_per_orbit": placed, "known": sorted(known), "frames_placed": best.num_reg_images(), "frames_total": total, "points": best.num_points3D(),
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


# how readily Brush adds splats: gradient threshold and share of the candidates. On five orbits "fine" scored 25.7 dB with 149,000 splats, "normal" 25.1 dB with 40,000
GROWTH = {"normal": (4e-5, 0.1), "fine": (1e-5, 0.2)}


def train(work, steps, max_splats, alpha_weight=1.0, sh_degree=3, detail="normal", progress=None):
    """Returns the held-out PSNR. Brush only reports progress to a terminal, so give it one."""
    cmd = [ROOT / "tools/brush/brush_app", work, "--total-steps", steps, "--max-splats", max_splats, "--growth-stop-iter", steps // 2,
           "--export-every", steps, "--export-path", work, "--export-name", "splat.ply", "--eval-split-every", 10, "--eval-every", steps,
           "--eval-save-to-disk", "--match-alpha-weight", alpha_weight, "--sh-degree", sh_degree,
           "--growth-grad-threshold", GROWTH[detail][0], "--growth-select-fraction", GROWTH[detail][1]]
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
    p.add_argument("--detail", choices=GROWTH, default="fine", help="fine adds more, smaller splats: sharper, but a larger file")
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
    turns = build_images(a.runs, work)
    solve_cameras(work, a.threads, turns)
    print(f"cameras: {time.time() - t:.0f}s")
    if not a.cameras_only:
        t = time.time()
        print(f"held-out PSNR on the person: {train(work, a.steps, a.max_splats, detail=a.detail)} dB")
        print(f"training: {time.time() - t:.0f}s -> {work / 'splat.ply'}")
