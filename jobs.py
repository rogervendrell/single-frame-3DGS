"""One unit of work, run by app.py as a separate process so it can be cancelled safely.

jobs.py '<json>'   Prints one JSON object per line: {"phase":..., "progress":0..1} while working, {"result": {...}} at the end.
"""
import asyncio, json, os, re, shutil, subprocess, sys, time, uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import crossview, guided, orbit

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT / "projects"
COMFY = "http://127.0.0.1:8188"


def say(phase=None, progress=None, **more):
    print(json.dumps({k: v for k, v in {"phase": phase, "progress": progress, **more}.items() if v is not None}), flush=True)


class Failed(Exception):
    pass


# ---------- ComfyUI ----------

def comfy_running():
    try:
        orbit.call(COMFY + "/system_stats")
        return True
    except OSError:
        return False


def start_comfy(fresh):
    """A clean restart before every video: leftovers from earlier jobs are enough to run out of graphics memory."""
    if not fresh and comfy_running():
        return
    say("Starting the image engine")
    if subprocess.run([ROOT / "start_comfy.sh"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        raise Failed("ComfyUI did not start. The last lines of comfy.log say why.")


def stop_comfy():
    subprocess.run(["systemctl", "--user", "stop", "sf3dgs-comfy"], stderr=subprocess.DEVNULL)


def comfy_error(messages):
    for kind, info in messages:
        if kind == "execution_error":
            text = f"{info['node_type']}: {info['exception_message']}"
            if "memory" in text.lower() or "OOM" in text:
                return "The graphics card ran out of memory. Close other programs that use it, or choose a smaller size."
            return text[:1500]
    return "ComfyUI stopped without an explanation; see comfy.log"


async def _run(wf, labels):
    import aiohttp
    client = uuid.uuid4().hex
    async with aiohttp.ClientSession() as http, http.ws_connect(f"{COMFY}/ws?clientId={client}", max_msg_size=0, heartbeat=None) as ws:
        async with http.post(COMFY + "/prompt", json={"prompt": wf, "client_id": client}) as r:
            body = await r.json()
            if r.status != 200:
                raise Failed("ComfyUI rejected the request: " + json.dumps(body)[:1500])
        pid = body["prompt_id"]
        while True:
            try:
                msg = await ws.receive(timeout=20)
            except asyncio.TimeoutError:
                msg = None
            if msg is not None and msg.type == aiohttp.WSMsgType.TEXT:
                m = json.loads(msg.data)
                d = m.get("data", {})
                if m["type"] == "executing" and d.get("node") in labels:
                    say(labels[d["node"]], 0)
                elif m["type"] == "progress" and d.get("node") in labels:
                    say(labels[d["node"]], d["value"] / max(d["max"], 1), step=f"{d['value']}/{d['max']}")
                if m["type"] not in ("execution_success", "execution_error", "execution_interrupted"):
                    continue
            elif msg is not None and msg.type != aiohttp.WSMsgType.BINARY:
                raise Failed("The image engine stopped, most likely because the computer ran out of memory. Close other programs and try again.")
            async with http.get(f"{COMFY}/history/{pid}") as r:
                h = await r.json()
            if pid in h:
                if h[pid]["status"]["status_str"] != "success":
                    raise Failed(comfy_error(h[pid]["status"]["messages"]))
                return


def run_comfy(wf, labels):
    asyncio.run(_run(wf, labels))


VIDEO_LABELS = {"mask": "Separating the person", "geo": "Measuring depth", "warp": "Moving the camera", "clip": "Loading the text model", "cond": "Reading the prompt",
                "unet": "Loading the video model", "sample": "Generating the video", "decode": "Decoding frames", "frames": "Saving frames"}


def fresh_dir(path):
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir(parents=True)


def rel(path):
    return str(path.relative_to(PROJECTS))


# ---------- jobs ----------

def cutout(j):
    """Find the person in the (cropped) photo; writes auto_mask.png."""
    p = PROJECTS / j["project"]
    for f in p.glob("auto_mask*"):
        f.unlink()
    n = lambda cls, **inputs: {"class_type": cls, "inputs": inputs}
    start_comfy(False)
    run_comfy({
        "img": n("LoadImage", image=rel(p / "photo_cropped.png") + " [output]"),
        "bg": n("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors"),
        "mask": n("RemoveBackground", bg_removal_model=["bg", 0], image=["img", 0]),
        "toimg": n("MaskToImage", mask=["mask", 0]),
        "save": n("SaveImage", images=["toimg", 0], filename_prefix=rel(p / "auto_mask")),
    }, {"mask": "Separating the person"})
    next(p.glob("auto_mask_*.png")).rename(p / "auto_mask.png")
    return {}


def main_orbit(j):
    d = PROJECTS / j["project"] / "orbits" / j["orbit"]
    keep = (d / "input.png").read_bytes()
    fresh_dir(d)
    (d / "input.png").write_bytes(keep)
    start_comfy(True)
    a = SimpleNamespace(image=rel(d / "input.png") + " [output]", name=rel(d), grey=False, width=j["width"], height=j["height"], length=j.get("length", 124),
                        steps=j["steps"], model="int8", turbo=1.0, seed=j["seed"])
    run_comfy(orbit.workflow(a, j["prompt"]), VIDEO_LABELS)
    return finish_orbit(d, j.get("length", 124)) | try_measure(d)


def try_measure(d):
    try:
        return measure_orbit(d)
    except Exception as e:  # the video is still worth keeping
        return {"camera": None, "camera_error": str(e)[:500]}


def measure(j):
    return measure_orbit(PROJECTS / j["project"] / "orbits" / j["orbit"])


def finish_orbit(d, expected=124):
    frames = len(list(d.glob("frame_*.png")))
    if frames != expected:
        raise Failed(f"Expected {expected} frames but found {frames}")
    return {"frames": frames}


def measure_orbit(d):
    """Solve the main orbit's cameras: gives the field of view that extra orbits need, and shows whether it is a clean circle."""
    import pycolmap, splat
    ensure_masks(d, fresh=True)
    stop_comfy()
    work = d / "_solve"
    fresh_dir(work)
    try:
        say("Working out the camera path")
        turns = splat.build_images({"main": d}, work)
        rec = splat.solve_cameras(work, splat.THREADS, turns)
        splat.save_cameras(d / "cameras.json", splat.orbit_cameras(rec, "main"))
        ims, centre, axis = splat.orbit_geometry(rec, "main")
        cam = rec.cameras[ims[0].camera_id]
        v = np.array([i.projection_center() for i in ims]) - centre
        v -= np.outer(v @ axis, axis)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        steps = np.degrees(np.arctan2(np.cross(v[:-1], v[1:]) @ axis, (v[:-1] * v[1:]).sum(1)))
        return {"camera": {"hfov": round(float(np.degrees(2 * np.arctan(cam.width / 2 / cam.params[0]))), 2), "placed": len(ims),
                           "sweep": round(float(steps.sum()), 1), "error_px": round(rec.compute_mean_reprojection_error(), 2)}, "camera_error": None}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def ensure_masks(d, fresh=False):
    import splat
    have = len(list(d.glob("mask_*.png")))
    if have == len(list(d.glob("frame_*.png"))) and have:
        return
    for f in d.glob("mask_*.png"):
        f.unlink()
    start_comfy(fresh)
    say("Separating the person in every frame")
    splat.make_masks(rel(d), COMFY)


def film_splat(j, d):
    """Film the guiding splat from the new camera height. A separate process, so that its graphics memory is free again afterwards."""
    work = PROJECTS / j["project"] / "splats" / j["guide"]
    if not (work / "splat.ply").exists() or not (work / "sparse/0").exists():
        raise Failed("The splat that should guide this orbit is gone.")
    stop_comfy()
    say("Filming the splat from the new height")
    r = subprocess.run([sys.executable, ROOT / "render.py", work, j["base"], d, "--elevation", str(j["elevation"]), "--width", str(j["width"]),
                        "--height", str(j["height"]), "--frames", str(j["length"]), "--keys", str(j["keys"])], capture_output=True, text=True)
    if r.returncode:
        print(r.stderr, file=sys.stderr)
        raise Failed("The splat could not be filmed: " + (r.stderr.strip().splitlines() or ["no explanation"])[-1][:500])
    return json.loads(r.stdout.strip().splitlines()[-1])


def guided_orbit(j, d):
    film = film_splat(j, d)
    if j["preview"]:
        return {"zoom": film["zoom"]}
    refs = guided.references(rel(PROJECTS / j["project"] / "orbits" / j["base"]), j["refs"])
    if not refs:
        raise Failed("The frames of the main orbit are gone, and they show the video model what the person looks like.")
    start_comfy(True)
    lora = guided.speedup()
    run_comfy(guided.workflow(SimpleNamespace(name=rel(d), keys=film["keys"], refs=refs, width=j["width"], height=j["height"], length=j["length"],
                                              steps=j["steps"], seed=j["seed"], lora=lora)), VIDEO_LABELS)
    stop_comfy()
    return finish_orbit(d, j["length"]) | {"zoom": film["zoom"], "lora": lora}


def extra_orbit(j):
    """Another camera height, made from a splat (guide) or straight from the main orbit's video. preview: only the rough geometry, which is quick."""
    base, d = (PROJECTS / j["project"] / "orbits" / j[k] for k in ("base", "orbit"))
    fresh_dir(d)
    if j.get("guide"):
        return guided_orbit(j, d)
    start_comfy(True)
    a = SimpleNamespace(run=rel(base), name=rel(d), elevation=j["elevation"], azimuth=0.0, hfov=j["hfov"], width=j["width"], height=j["height"],
                        steps=j["steps"], seed=j["seed"], length=j.get("length", 124), warp_only=j["preview"])
    run_comfy(crossview.workflow(a), VIDEO_LABELS)
    stop_comfy()
    return {} if j["preview"] else finish_orbit(d, j.get("length", 124))


def train_splat(j):
    import pycolmap, splat
    p = PROJECTS / j["project"]
    work = p / "splats" / j["splat"]
    fresh_dir(work)
    runs = {o: p / "orbits" / o for o in j["orbits"]}
    for d in runs.values():
        ensure_masks(d)
    stop_comfy()
    say("Preparing the frames")
    skip = {o: set(v) for o, v in j["excluded"].items()}
    turns = splat.build_images(runs, work, skip)
    if j.get("reuse_cameras"):
        shutil.copytree(p / "splats" / j["reuse_cameras"] / "sparse", work / "sparse")
        rec = pycolmap.Reconstruction(work / "sparse/0")
    else:
        say("Working out the camera positions")
        rec = splat.solve_cameras(work, splat.THREADS, turns, j.get("heights", {}), splat.known_cameras(runs, j["main"]))
    placed = {o: sum(i.name.startswith(o + "/") and i.has_pose for i in rec.images.values()) for o in runs}
    if placed[j["main"]] < 20:
        raise Failed("Too few frames of the main orbit could be positioned to train a splat.")
    info = {"placed": placed, "used": {o: len(list((work / "images" / o).glob("*.png"))) for o in runs}, "error_px": round(rec.compute_mean_reprojection_error(), 2),
            "view": splat.viewer_camera(rec, j["main"]), "heights": splat.orbit_heights(rec, j["main"], [o for o in runs if placed[o] > 20])}
    say("Training the splat", 0)
    t = time.time()
    info["psnr"] = splat.train(work, j["steps"], j["max_splats"], alpha_weight=j["edge_weight"], sh_degree=j["sh_degree"], detail=j.get("detail", "normal"), progress=lambda x: say("Training the splat", x))
    info["train_seconds"] = round(time.time() - t)
    if j.get("rounds") and (info["psnr"] or 0) < 15:  # nobody is watching, so don't build hours of work on a splat that fell apart
        raise Failed("The splat doesn't resemble its own orbits, so the rounds stop here. Check the orbits it was made from.")
    ply = work / "splat.ply"
    if not ply.exists():
        raise Failed("Training ended without writing a splat; see the job log.")
    with ply.open("rb") as f:
        info["count"] = int(re.search(rb"element vertex (\d+)", f.read(4000)).group(1))
    if j["tidy"]:
        for x in work.iterdir():
            if x.name not in ("splat.ply", "sparse"):
                shutil.rmtree(x) if x.is_dir() else x.unlink()
    return {"info": info}


KINDS = {"cutout": cutout, "main": main_orbit, "measure": measure, "extra": extra_orbit, "splat": train_splat}

if __name__ == "__main__":
    job = json.loads(sys.argv[1])
    try:
        print(json.dumps({"result": KINDS[job["kind"]](job)}), flush=True)
    except (Failed, SystemExit) as e:
        print(json.dumps({"error": str(e)}), flush=True)
        sys.exit(1)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(json.dumps({"error": f"{type(e).__name__}: {e}"[:1500]}), flush=True)
        sys.exit(1)
