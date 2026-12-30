"""Local web interface: photo -> cut-out -> orbit videos -> Gaussian splat. Start it with ./start.sh

Everything lives in projects/<id>/: project.json (written only by this process), the photo files, orbits/<id>/ and splats/<id>/.
"""
import asyncio, io, json, os, random, re, shutil, signal, subprocess, sys, time, uuid
from pathlib import Path

import numpy as np
from aiohttp import web
from PIL import Image, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT / "projects"
WEB = ROOT / "web"
PORT = int(os.environ.get("SF3DGS_PORT", 8200))
GREY = 128
PROMPTS = {True: (ROOT / "prompts/orbit_grey_person.txt").read_text(), False: (ROOT / "prompts/orbit_realscene_caption.txt").read_text()}
# pixel budgets of one frame; the sizes that were tried on an 8 GB card
MAIN_SIZES = {"draft": 416 * 800, "standard": 640 * 1216}
EXTRA_SIZES = {"draft": 416 * 800, "standard": 512 * 960, "large": 640 * 1216}


class Bad(Exception):
    """A problem to show to the user."""


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def read_json(path, default):
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return default


def new_id(prefix):
    return f"{prefix}-{uuid.uuid4().hex[:6]}"


def du(path):
    if path.is_file():
        return path.stat().st_size
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) if path.exists() else 0


# ---------- projects ----------

class Project:
    def __init__(self, pid):
        if not re.fullmatch(r"[a-z0-9-]{1,60}", pid) or not (PROJECTS / pid / "project.json").exists():
            raise Bad("That project no longer exists.")
        self.id, self.dir = pid, PROJECTS / pid
        self.data = read_json(self.dir / "project.json", {})

    def save(self):
        write_json(self.dir / "project.json", self.data)

    def find(self, kind, xid):
        for x in self.data[kind]:
            if x["id"] == xid:
                return x
        raise Bad(f"That {kind[:-1]} no longer exists.")

    def path(self, kind, xid):
        self.find(kind, xid)
        return self.dir / kind / xid


def all_projects():
    out = []
    for f in PROJECTS.glob("*/project.json"):
        d = read_json(f, None)
        if d:
            out.append((f.parent.name, d))
    return sorted(out, key=lambda x: -x[1]["created"])


# ---------- photo preparation ----------

def load_mask(p, size):
    """The mask to use: the user's touched-up one if there is one, else the automatic one; grown or shrunk by the edge setting."""
    f = p.dir / "edited_mask.png"
    f = f if f.exists() else p.dir / "auto_mask.png"
    if not f.exists():
        return None
    m = Image.open(f).convert("L").resize(size, Image.LANCZOS)
    e = int(p.data["photo"]["edge"])
    if e:
        m = m.filter(ImageFilter.MinFilter(2 * e + 1) if e > 0 else ImageFilter.MaxFilter(-2 * e + 1))
    return m


def canvas_box(p):
    """Photo size and the extra space around it (left/right, top), in photo pixels."""
    w, h = Image.open(p.dir / "photo_cropped.png").size
    if not p.data["photo"]["remove_bg"]:
        return w, h, 0, 0
    return w, h, round(w * p.data["photo"]["side_space"] / 100), round(h * p.data["photo"]["top_space"] / 100)


def frame_size(p, budget):
    """Width and height, multiples of 32 within the pixel budget, closest to the prepared photo's shape."""
    w, h, side, top = canvas_box(p)
    aspect = (w + 2 * side) / (h + top)
    best = None
    for cw in range(256, 1409, 32):
        for ch in range(256, 1409, 32):
            if cw * ch <= budget and cw * ch >= budget * 0.85:
                score = abs(np.log(cw / ch / aspect)) + 0.15 * (1 - cw * ch / budget)
                if best is None or score < best[0]:
                    best = (score, cw, ch)
    return best[1], best[2]


def compose(p, width, height):
    """The exact picture the video model starts from: the person on plain grey (or the whole photo, trimmed to fit)."""
    photo = Image.open(p.dir / "photo_cropped.png").convert("RGB")
    if not p.data["photo"]["remove_bg"]:
        return ImageOps.fit(photo, (width, height), Image.LANCZOS)
    mask = load_mask(p, photo.size)
    if mask is None:
        raise Bad("Separate the person from the background first.")
    w, h, side, top = canvas_box(p)
    W, H = w + 2 * side, h + top
    # pad to the exact shape; people cut off at the bottom stay on the bottom edge
    if W / H < width / height:
        W = round(H * width / height)
    else:
        H = round(W * height / width)
    touches_bottom = np.asarray(mask)[-3:].max() > 128
    y = H - h if touches_bottom else top + (H - h - top) // 2
    out = Image.new("RGB", (W, H), (GREY,) * 3)
    out.paste(photo, ((W - w) // 2, y), mask)
    return out.resize((width, height), Image.LANCZOS)


# ---------- job queue ----------

class Queue:
    def __init__(self):
        self.file = PROJECTS / "queue.json"
        self.timings = read_json(PROJECTS / "timings.json", {})
        self.jobs = read_json(self.file, [])
        self.proc, self.wake, self.idle_since = None, asyncio.Event(), time.time()
        for j in self.jobs:
            if j["state"] == "running":  # the interface was closed in the middle of it
                j |= {"state": "failed", "error": "The interface was closed while this was running.", "ended": time.time()}
                self.apply_failure(j)
        self.paused = any(j["state"] == "waiting" for j in self.jobs)  # never start long work by surprise after a restart
        self.save()

    def save(self):
        self.jobs = [j for j in self.jobs if j["state"] in ("waiting", "running")] + [j for j in self.jobs if j["state"] not in ("waiting", "running")][-30:]
        write_json(self.file, self.jobs)

    def active(self, **match):
        return [j for j in self.jobs if j["state"] in ("waiting", "running") and all(j["spec"].get(k) == v for k, v in match.items())]

    def add(self, title, key, guess, spec):
        """key groups jobs that take equally long; guess is the expected minutes until one has been timed."""
        j = {"id": new_id("job"), "title": title, "state": "waiting", "key": key, "expected": self.timings.get(key, guess * 60), "created": time.time(), "spec": spec}
        self.jobs.append(j)
        self.save()
        self.wake.set()
        return j

    def get(self, jid):
        for j in self.jobs:
            if j["id"] == jid:
                return j
        raise Bad("That job no longer exists.")

    async def cancel(self, jid):
        j = self.get(jid)
        if j["state"] == "waiting":
            j |= {"state": "cancelled", "ended": time.time()}
            self.apply_failure(j)
            self.save()
        elif j["state"] == "running" and self.proc:
            j["cancelling"] = True
            os.killpg(self.proc.pid, signal.SIGTERM)
            await stop_comfy()

    def apply_failure(self, j):
        """Put the thing this job was making into a state the user can act on."""
        s = j["spec"]
        try:
            p = Project(s["project"])
            error = j.get("error") or "Cancelled."
            if s["kind"] in ("main", "extra"):
                p.find("orbits", s["orbit"]).update(state="failed", error=error)
            elif s["kind"] == "measure":
                p.find("orbits", s["orbit"]).update(camera_error=error)
            elif s["kind"] == "splat":
                p.find("splats", s["splat"]).update(state="failed", error=error)
                shutil.rmtree(p.dir / "splats" / s["splat"], ignore_errors=True)
            elif s["kind"] == "cutout":
                p.data["photo"]["cutout_error"] = error
            p.save()
        except Bad:
            pass

    def apply_result(self, j, result):
        s = j["spec"]
        p = Project(s["project"])
        if s["kind"] in ("main", "extra", "measure"):
            state = {} if s["kind"] == "measure" else {"state": "preview" if s.get("preview") else "ready", "made_in": round(time.time() - j["started"]), "made": time.time()}
            p.find("orbits", s["orbit"]).update(**state, **result, error=None)
        elif s["kind"] == "splat":
            p.find("splats", s["splat"]).update(state="ready", error=None, made_in=round(time.time() - j["started"]), **result["info"])
        elif s["kind"] == "cutout":
            p.data["photo"].update(cutout_error=None, rev=p.data["photo"]["rev"] + 1)
        p.save()

    async def run(self):
        while True:
            self.wake.clear()
            j = next((j for j in self.jobs if j["state"] == "waiting"), None)
            if j and not self.paused:
                await self.run_one(j)
                self.idle_since = time.time()
                continue
            if self.idle_since and time.time() - self.idle_since > 300:  # give the memory back
                await stop_comfy()
                self.idle_since = None
            try:
                await asyncio.wait_for(self.wake.wait(), 30)
            except asyncio.TimeoutError:
                pass

    async def run_one(self, j):
        j |= {"state": "running", "started": time.time(), "phase": "Starting"}
        s, final = j["spec"], None
        try:
            p = Project(s["project"])
            if s["kind"] in ("main", "extra"):
                p.find("orbits", s["orbit"])["state"] = "running"
            elif s["kind"] == "splat":
                p.find("splats", s["splat"])["state"] = "running"
            p.save()
            self.save()
            log = (PROJECTS / "last_job.log").open("w")
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONUNBUFFERED": "1"}
            self.proc = await asyncio.create_subprocess_exec(sys.executable, str(ROOT / "jobs.py"), json.dumps(s), stdout=subprocess.PIPE, stderr=log,
                                                             start_new_session=True, env=env, limit=2 ** 22)
            async for line in self.proc.stdout:
                try:
                    m = json.loads(line)
                except ValueError:
                    m = None
                if isinstance(m, dict) and "phase" in m:
                    j |= {"phase": m["phase"], "progress": m.get("progress"), "step": m.get("step")}
                elif isinstance(m, dict) and ("result" in m or "error" in m):
                    final = m
                else:
                    log.write(line.decode(errors="replace"))
                    log.flush()
            await self.proc.wait()
            log.close()
            if final and "result" in final:
                self.apply_result(j, final["result"])
                j["state"] = "done"
                self.timings[j["key"]] = round(time.time() - j["started"])
                write_json(PROJECTS / "timings.json", self.timings)
            elif j.get("cancelling"):
                j["state"] = "cancelled"
            else:
                j |= {"state": "failed", "error": (final or {}).get("error") or "It stopped unexpectedly. Details are in projects/last_job.log"}
        except Exception as e:
            j |= {"state": "failed", "error": str(e)}
        if j["state"] != "done":
            self.apply_failure(j)
        j["ended"] = time.time()
        self.proc = None
        self.save()


async def stop_comfy():
    p = await asyncio.create_subprocess_exec("systemctl", "--user", "stop", "sf3dgs-comfy", stderr=subprocess.DEVNULL)
    await p.wait()


# ---------- API ----------

routes = web.RouteTableDef()
Q: Queue = None


def number(body, key, default, lo, hi, kind=int):
    try:
        v = kind(body.get(key, default))
    except (TypeError, ValueError):
        raise Bad(f"{key.replace('_', ' ').capitalize()} must be a number.")
    if not lo <= v <= hi:
        raise Bad(f"{key.replace('_', ' ').capitalize()} must be between {lo} and {hi}.")
    return v


def idle_check(p, message, **match):
    if Q.active(project=p.id, **match):
        raise Bad(message)


@routes.get("/api/state")
async def state(req):
    disk = shutil.disk_usage(PROJECTS)
    mem = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
    projects = [{"id": pid, "name": d["name"], "rev": d["photo"]["rev"], "orbits": sum(o["state"] == "ready" for o in d["orbits"]),
                 "splats": sum(s["state"] == "ready" for s in d["splats"])} for pid, d in all_projects()]
    return web.json_response({"projects": projects, "jobs": Q.jobs, "paused": Q.paused, "now": time.time(), "disk_free": disk.free, "ram_free": mem["MemAvailable"]})


@routes.get("/api/projects/{pid}")
async def project(req):
    p = Project(req.match_info["pid"])
    d = dict(p.data, id=p.id, prompts={"grey": PROMPTS[True], "scene": PROMPTS[False]}, has_mask=(p.dir / "auto_mask.png").exists() or (p.dir / "edited_mask.png").exists(),
             edited_mask=(p.dir / "edited_mask.png").exists(), sizes={k: frame_size(p, v) for k, v in MAIN_SIZES.items()},
             extra_sizes={k: frame_size(p, v) for k, v in EXTRA_SIZES.items()}, timings=Q.timings)
    return web.json_response(d)


@routes.post("/api/projects")
async def create(req):
    form = await req.post()
    if "photo" not in form or not getattr(form["photo"], "file", None):
        raise Bad("Choose a photo first.")
    try:
        img = ImageOps.exif_transpose(Image.open(form["photo"].file)).convert("RGB")
    except Exception:
        raise Bad("That file could not be read as a picture. JPG, PNG and WebP work; convert HEIC photos to JPG first.")
    img.thumbnail((2400, 2400), Image.LANCZOS)
    if min(img.size) < 128:
        raise Bad("That picture is too small: each side needs at least 128 pixels.")
    name = (str(form.get("name") or "").strip() or Path(form["photo"].filename).stem)[:80]
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:30] or "person"
    pid = new_id(slug)
    d = PROJECTS / pid
    d.mkdir(parents=True)
    img.save(d / "photo.png")
    img.save(d / "photo_cropped.png")
    write_json(d / "project.json", {"name": name, "created": time.time(), "orbits": [], "splats": [], "photo": {
        "size": img.size, "crop": None, "remove_bg": True, "edge": 0, "side_space": 0, "top_space": 0, "approved": False, "rev": 1}})
    start_cutout(Project(pid))
    return web.json_response({"id": pid})


def start_cutout(p):
    if not Q.active(project=p.id, kind="cutout"):
        p.data["photo"]["cutout_error"] = None
        p.save()
        Q.add(f"Separate the person · {p.data['name']}", "cutout", 0.7, {"kind": "cutout", "project": p.id})


@routes.post("/api/projects/{pid}/rename")
async def rename(req):
    body = await req.json()
    p = Project(req.match_info["pid"])
    p.data["name"] = str(body.get("name", "")).strip()[:80] or p.data["name"]
    p.save()
    return web.json_response({})


@routes.post("/api/projects/{pid}/photo")
async def photo(req):
    """Change crop or cut-out settings. Any change withdraws the approval."""
    body = await req.json()
    p = Project(req.match_info["pid"])
    ph = p.data["photo"]
    if body.keys() == {"approved"}:
        if body["approved"]:
            compose(p, 64, 64)  # complains if there is no cut-out yet
        ph["approved"] = bool(body["approved"])
        p.save()
        return web.json_response({})
    idle_check(p, "Wait until the person has been separated.", kind="cutout")
    recut = False
    if "crop" in body:
        img = Image.open(p.dir / "photo.png")
        crop = body["crop"]
        if crop:
            x0, y0, x1, y1 = (int(max(0, v)) for v in crop)
            x1, y1 = min(x1, img.width), min(y1, img.height)
            if x1 - x0 < 128 or y1 - y0 < 128:
                raise Bad("The crop is too small: each side needs at least 128 pixels.")
            crop = [x0, y0, x1, y1]
            img = img.crop(crop)
        img.save(p.dir / "photo_cropped.png")
        ph["crop"] = crop or None
        for f in ("auto_mask.png", "edited_mask.png"):
            (p.dir / f).unlink(missing_ok=True)
        recut = True
    if "remove_bg" in body:
        ph["remove_bg"] = bool(body["remove_bg"])
    ph["edge"] = number(body, "edge", ph["edge"], -5, 8)
    ph["side_space"] = number(body, "side_space", ph["side_space"], 0, 60)
    ph["top_space"] = number(body, "top_space", ph["top_space"], 0, 30)
    ph["approved"] = False
    ph["rev"] += 1
    p.save()
    if recut:
        start_cutout(p)
    return web.json_response({})


@routes.post("/api/projects/{pid}/cutout")
async def recut(req):
    start_cutout(Project(req.match_info["pid"]))
    return web.json_response({})


@routes.get("/api/projects/{pid}/prepared.png")
async def prepared(req):
    p = Project(req.match_info["pid"])
    out = io.BytesIO()
    (await asyncio.to_thread(compose, p, *frame_size(p, MAIN_SIZES["standard"]))).save(out, "PNG", compress_level=1)
    return web.Response(body=out.getvalue(), content_type="image/png", headers={"Cache-Control": "no-store"})


@routes.post("/api/projects/{pid}/mask")
async def save_mask(req):
    """Body: a PNG with the hand-corrected mask (white = person), or empty to go back to the automatic one."""
    data = await req.read()
    p = Project(req.match_info["pid"])
    if data:
        size = Image.open(p.dir / "photo_cropped.png").size
        Image.open(io.BytesIO(data)).convert("L").resize(size, Image.LANCZOS).save(p.dir / "edited_mask.png")
    else:
        (p.dir / "edited_mask.png").unlink(missing_ok=True)
    p.data["photo"].update(approved=False, rev=p.data["photo"]["rev"] + 1)
    p.save()
    return web.json_response({})


def queue_orbit(p, o, preview=False):
    """(Re)generate an orbit from its stored settings."""
    d = p.dir / "orbits" / o["id"]
    o.update(state="waiting", error=None, verdict=None, excluded=[], camera_error=None)
    spec = {"project": p.id, "orbit": o["id"], "seed": o["seed"], "steps": o["steps"], "width": o["width"], "height": o["height"]}
    px = o["width"] * o["height"]
    if o["kind"] == "main":
        o["camera"] = None
        if not (d / "input.png").exists():
            d.mkdir(parents=True, exist_ok=True)
            compose(p, o["width"], o["height"]).save(d / "input.png")
        p.save()
        Q.add(f"Main orbit · {p.data['name']}", f"main-{px}-{o['steps']}", 11.3 * (px / 778240) ** 1.17 * o["steps"] / 8 + 2.5, spec | {"kind": "main", "prompt": o["prompt"]})
    else:
        base = p.find("orbits", o["base"])
        if not base.get("camera"):
            raise Bad("The main orbit's camera has not been measured yet. Use “Measure the camera” on it first.")
        if not (p.dir / "orbits" / base["id"] / "orbit_00001_.mp4").exists():
            raise Bad("The main orbit's video has been deleted, and extra orbits are made from it.")
        p.save()
        minutes = 1.5 if preview else (7.5 + 2.98 * o["steps"]) * (px / 491520) ** 1.17
        Q.add(f"{'Preview' if preview else 'Orbit'} {o['elevation']:+g}°".replace("-", "−") + f" · {p.data['name']}", "preview" if preview else f"extra-{px}-{o['steps']}", minutes,
              spec | {"kind": "extra", "base": base["id"], "elevation": o["elevation"], "hfov": base["camera"]["hfov"], "preview": preview})


@routes.post("/api/projects/{pid}/orbits")
async def add_orbit(req):
    body = await req.json()
    p = Project(req.match_info["pid"])
    seed = number(body, "seed", random.randrange(2 ** 31), 0, 2 ** 53)
    if body.get("kind") == "main":
        if not p.data["photo"]["approved"]:
            raise Bad("Check and approve the photo first.")
        size = frame_size(p, MAIN_SIZES[body.get("quality") if body.get("quality") in MAIN_SIZES else "standard"])
        o = {"id": new_id("main"), "kind": "main", "width": size[0], "height": size[1], "steps": number(body, "steps", 8, 4, 20), "seed": seed, "created": time.time(),
             "prompt": str(body.get("prompt") or "").strip() or PROMPTS[p.data["photo"]["remove_bg"]]}
        p.data["orbits"].append(o)
        queue_orbit(p, o)
        return web.json_response({"id": o["id"]})
    base = p.find("orbits", body.get("base"))
    if base["kind"] != "main" or base["state"] != "ready":
        raise Bad("Extra orbits need a finished main orbit.")
    quality = body.get("quality") if body.get("quality") in EXTRA_SIZES else "standard"
    budget, aspect = EXTRA_SIZES[quality], base["width"] / base["height"]
    size = min(((w, h) for w in range(256, 1409, 32) for h in range(256, 1409, 32) if budget * 0.85 <= w * h <= budget),
               key=lambda s: abs(np.log(s[0] / s[1] / aspect)) + 0.15 * (1 - s[0] * s[1] / budget))
    steps = number(body, "steps", 4, 4, 8)
    if steps not in (4, 8):
        raise Bad("Extra orbits use 4 or 8 steps.")
    angles = body.get("elevations")
    if not isinstance(angles, list) or not 1 <= len(angles) <= 12:
        raise Bad("Choose between 1 and 12 angles.")
    ids = []
    for angle in [number({"angle": a}, "angle", 0, -45, 60, float) for a in angles]:
        if angle == 0:
            raise Bad("0° is the main orbit itself; choose another angle.")
        o = {"id": new_id("extra"), "kind": "extra", "base": base["id"], "elevation": angle, "width": size[0], "height": size[1], "steps": steps, "seed": seed, "created": time.time()}
        p.data["orbits"].append(o)
        try:
            queue_orbit(p, o, bool(body.get("preview")))
        except Bad:
            p.data["orbits"].remove(o)
            p.save()
            raise
        ids.append(o["id"])
    return web.json_response({"ids": ids})


@routes.post("/api/projects/{pid}/orbits/{oid}")
async def change_orbit(req):
    body = await req.json()
    p = Project(req.match_info["pid"])
    o = p.find("orbits", req.match_info["oid"])
    action = body.get("action")
    if action == "verdict":
        o["verdict"] = body["value"] if body.get("value") in ("good", "bad") else None
    elif action == "exclude":
        frames = {int(x) for x in body.get("frames", [])}
        if not all(1 <= f <= 124 for f in frames):
            raise Bad("Frame numbers run from 1 to 124.")
        o["excluded"] = sorted(frames)
    elif action in ("retry", "generate", "measure"):
        idle_check(p, "This orbit is already in the queue.", orbit=o["id"])
        if action == "measure":
            if not (p.dir / "orbits" / o["id"] / "frame_00001_.png").exists():
                raise Bad("This orbit's frames have been deleted.")
            Q.add(f"Measure the camera · {p.data['name']}", "measure", 3, {"kind": "measure", "project": p.id, "orbit": o["id"]})
        else:
            if any(x.get("base") == o["id"] for x in p.data["orbits"]):
                raise Bad("Other orbits were made from this one. Generate a new main orbit instead.")
            if action == "retry" and body.get("new_seed"):
                o["seed"] = random.randrange(2 ** 31)
            queue_orbit(p, o)
        return web.json_response({})
    else:
        raise Bad("Unknown action.")
    p.save()
    return web.json_response({})


@routes.delete("/api/projects/{pid}/orbits/{oid}")
async def delete_orbit(req):
    p = Project(req.match_info["pid"])
    o = p.find("orbits", req.match_info["oid"])
    doomed = [o["id"]] + [x["id"] for x in p.data["orbits"] if x.get("base") == o["id"]]
    busy = [j for j in Q.active(project=p.id) if j["spec"].get("orbit") in doomed or set(j["spec"].get("orbits", [])) & set(doomed)]
    if busy:
        raise Bad("A job in the queue still needs this orbit. Cancel it first.")
    p.data["orbits"] = [x for x in p.data["orbits"] if x["id"] not in doomed]
    p.save()
    for d in doomed:
        await asyncio.to_thread(shutil.rmtree, p.dir / "orbits" / d, True)
    return web.json_response({})


@routes.post("/api/projects/{pid}/splats")
async def add_splat(req):
    body = await req.json()
    p = Project(req.match_info["pid"])
    orbits = [p.find("orbits", x) for x in dict.fromkeys(body.get("orbits", []))]
    mains = [o for o in orbits if o["kind"] == "main"]
    if len(mains) != 1:
        raise Bad("Choose exactly one main orbit.")
    for o in orbits:
        if o["state"] != "ready" or not (p.dir / "orbits" / o["id"] / "frame_00001_.png").exists():
            raise Bad("One of the chosen orbits isn't finished, or its frames have been deleted.")
        if o["kind"] == "extra" and o["base"] != mains[0]["id"]:
            raise Bad("All extra orbits must come from the chosen main orbit; two different main orbits never match exactly.")
        if len(o.get("excluded", [])) > 100:
            raise Bad("An orbit has almost all of its frames left out. Untick it or bring some frames back.")
    s = {"id": new_id("splat"), "created": time.time(), "state": "waiting", "orbits": [o["id"] for o in orbits],
         "labels": ["main" if o["kind"] == "main" else f"{o['elevation']:+g}°".replace("-", "−") for o in orbits], "steps": number(body, "steps", 12000, 1000, 60000),
         "max_splats": number(body, "max_splats", 500000, 10000, 3000000), "sh_degree": number(body, "sh_degree", 3, 0, 3),
         "edge_weight": number(body, "edge_weight", 1.0, 0, 20, float), "tidy": bool(body.get("tidy", True)),
         "excluded": {o["id"]: o.get("excluded", []) for o in orbits}}
    # the slow camera step depends only on the frames, so an earlier splat of the same frames can lend its cameras
    same = [x for x in p.data["splats"] if x["state"] == "ready" and sorted(x["orbits"]) == sorted(s["orbits"]) and x.get("excluded") == s["excluded"]
            and (p.dir / "splats" / x["id"] / "sparse/0").exists() and all(o["created"] < x["created"] and o.get("made", 0) < x["created"] for o in orbits)]
    p.data["splats"].append(s)
    p.save()
    n = len(orbits)
    Q.add(f"Splat from {n} orbit{'s' * (n > 1)} · {p.data['name']}", f"splat-{n}-{s['steps']}-{bool(same)}", (0 if same else 1.9 * n ** 1.5) + 0.5 * n + 2.8 * s["steps"] / 12000,
          {k: s[k] for k in ("orbits", "excluded", "steps", "max_splats", "sh_degree", "edge_weight", "tidy")}
          | {"kind": "splat", "project": p.id, "splat": s["id"], "main": mains[0]["id"], "reuse_cameras": same[-1]["id"] if same else None})
    return web.json_response({"id": s["id"]})


@routes.delete("/api/projects/{pid}/splats/{sid}")
async def delete_splat(req):
    p = Project(req.match_info["pid"])
    s = p.find("splats", req.match_info["sid"])
    if [j for j in Q.active(project=p.id) if s["id"] in (j["spec"].get("splat"), j["spec"].get("reuse_cameras"))]:
        raise Bad("A job in the queue still needs this splat. Cancel it first.")
    p.data["splats"].remove(s)
    p.save()
    await asyncio.to_thread(shutil.rmtree, p.dir / "splats" / s["id"], True)
    return web.json_response({})


# ---------- files ----------

def file_groups(p):
    """Everything on disk, grouped the way a user would want to delete it."""
    out = []
    for s in p.data["splats"]:
        d = p.dir / "splats" / s["id"]
        if d.exists():
            work = [x for x in d.iterdir() if x.name not in ("splat.ply", "sparse")]
            out.append({"id": f"splat:{s['id']}", "kind": "splat", "item": s["id"], "paths": [d / "splat.ply", d / "sparse"]})
            out.append({"id": f"work:{s['id']}", "kind": "work", "item": s["id"], "paths": work})
    for o in p.data["orbits"]:
        d = p.dir / "orbits" / o["id"]
        if d.exists():
            files = list(d.iterdir())
            frames = [x for x in files if x.name.startswith(("frame_", "mask_", "_solve"))]
            out.append({"id": f"frames:{o['id']}", "kind": "frames", "item": o["id"], "paths": frames})
            out.append({"id": f"video:{o['id']}", "kind": "video", "item": o["id"], "paths": [x for x in files if x not in frames]})
    for g in out:
        g["bytes"] = sum(du(x) for x in g["paths"])
    return [g for g in out if g["bytes"]]


@routes.get("/api/projects/{pid}/files")
async def files(req):
    p = Project(req.match_info["pid"])
    groups = await asyncio.to_thread(file_groups, p)
    total = await asyncio.to_thread(du, p.dir)
    return web.json_response({"groups": [{k: g[k] for k in ("id", "kind", "item", "bytes")} for g in groups], "total": total, "photo": total - sum(g["bytes"] for g in groups)})


@routes.post("/api/projects/{pid}/files/delete")
async def delete_files(req):
    body = await req.json()
    p = Project(req.match_info["pid"])
    idle_check(p, "This project still has work in the queue. Wait for it or cancel it before deleting files.")
    wanted, freed = set(body.get("ids", [])), 0
    for g in file_groups(p):
        if g["id"] not in wanted:
            continue
        freed += g["bytes"]
        for x in g["paths"]:
            shutil.rmtree(x, ignore_errors=True) if x.is_dir() else x.unlink(missing_ok=True)
        if g["kind"] == "splat":
            p.data["splats"] = [s for s in p.data["splats"] if s["id"] != g["item"]]
            shutil.rmtree(p.dir / "splats" / g["item"], ignore_errors=True)
        elif g["kind"] == "frames":
            p.find("orbits", g["item"])["frames_deleted"] = True
    # an orbit with nothing left on disk has nothing left to show
    p.data["orbits"] = [o for o in p.data["orbits"] if o["state"] != "ready" or any((p.dir / "orbits" / o["id"]).glob("*"))]
    p.save()
    return web.json_response({"freed": freed})


@routes.delete("/api/projects/{pid}")
async def delete_project(req):
    p = Project(req.match_info["pid"])
    idle_check(p, "This project still has work in the queue. Cancel it first.")
    await asyncio.to_thread(shutil.rmtree, p.dir)
    Q.jobs = [j for j in Q.jobs if j["spec"]["project"] != p.id]  # its name also appears in the job history
    Q.save()
    return web.json_response({})


@routes.get("/api/projects/{pid}/splats/{sid}/{name}.ply")
async def download(req):
    p = Project(req.match_info["pid"])
    f = p.path("splats", req.match_info["sid"]) / "splat.ply"
    if not f.exists():
        raise web.HTTPNotFound()
    headers = {"Content-Disposition": "attachment"} if "download" in req.query else {}
    return web.FileResponse(f, headers=headers)


@routes.get("/files/{pid}/{path:.+}")
async def media(req):
    p = Project(req.match_info["pid"])
    f = (p.dir / req.match_info["path"]).resolve()
    if not f.is_relative_to(p.dir.resolve()) or f.suffix not in (".png", ".mp4") or not f.is_file():
        raise web.HTTPNotFound()
    return web.FileResponse(f, headers={"Cache-Control": "no-cache"})


# ---------- queue controls ----------

@routes.post("/api/queue")
async def queue_control(req):
    body = await req.json()
    if "paused" in body:
        Q.paused = bool(body["paused"])
        Q.wake.set()
    if "cancel" in body:
        await Q.cancel(body["cancel"])
    if body.get("clear"):
        Q.jobs = [j for j in Q.jobs if j["state"] in ("waiting", "running")]
        Q.save()
    return web.json_response({})


@routes.get("/")
async def index(req):
    return web.FileResponse(WEB / "index.html", headers={"Cache-Control": "no-cache"})


@web.middleware
async def guard(req, handler):
    """Only this computer's own page may talk to the server, even though any website open in the browser could try."""
    hosts = {f"localhost:{PORT}", f"127.0.0.1:{PORT}"}
    if req.host not in hosts:
        raise web.HTTPForbidden(text="Open this page through http://localhost")
    if req.method not in ("GET", "HEAD") and req.headers.get("Origin", "").removeprefix("http://") not in hosts:
        raise web.HTTPForbidden(text="Cross-site request refused")
    try:
        return await handler(req)
    except Bad as e:
        return web.json_response({"error": str(e)}, status=400)
    except ValueError:
        return web.json_response({"error": "The request could not be understood."}, status=400)


async def lifespan(app):
    global Q
    Q = Queue()
    task = asyncio.create_task(Q.run())
    yield
    task.cancel()
    if Q.proc:
        os.killpg(Q.proc.pid, signal.SIGTERM)
        for j in Q.active():
            if j["state"] == "running":
                j |= {"state": "failed", "error": "The interface was closed while this was running.", "ended": time.time()}
                Q.apply_failure(j)
        Q.save()
    await stop_comfy()


if __name__ == "__main__":
    PROJECTS.mkdir(exist_ok=True)
    app = web.Application(middlewares=[guard], client_max_size=100 * 2 ** 20)
    app.add_routes(routes)
    app.router.add_static("/web", WEB)
    app.cleanup_ctx.append(lifespan)
    print(f"Open http://localhost:{PORT}  (Ctrl+C to stop)", flush=True)
    web.run_app(app, host="127.0.0.1", port=PORT, print=None)
