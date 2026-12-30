"""Redraw an orbit in higher quality, guided by a splat render: noise the render part-way, then let H3 + ORB360 finish it.

refine.py <photo in ComfyUI/input> <guide .mp4 from render.py> <new name>
"""
import argparse, json, shutil, threading, time, uuid

from orbit import ROOT, call, monitor, workflow


def refine_workflow(a, guide):
    n = lambda cls, **inputs: {"class_type": cls, "inputs": inputs}
    a.grey, a.turbo, a.model, a.length = True, 1.0, "int8", 124
    wf = workflow(a, (ROOT / "prompts/orbit_grey_person.txt").read_text())
    wf |= {
        "guidevid": n("LoadVideo", file=guide),
        "guideimg": n("GetVideoComponents", video=["guidevid", 0]),
        "guidelat": n("VAEEncode", pixels=["guideimg", 0], vae=["vae", 0]),
        "empty": n("LTXVSeparateAVLatent", av_latent=["cond", 1]),
        "start": n("LTXVConcatAVLatent", video_latent=["guidelat", 0], audio_latent=["empty", 1]),
    }
    wf["sample"]["inputs"]["latent_image"] = ["start", 0]
    wf["sigmas"]["inputs"]["denoise"] = a.denoise
    return wf


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("guide")
    p.add_argument("name")
    p.add_argument("--denoise", type=float, default=0.3, help="how much to redraw; H3's schedule is noise-heavy, so 0.3 already changes a lot")
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--width", type=int, default=704)
    p.add_argument("--height", type=int, default=1344)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--server", default="http://127.0.0.1:8188")
    a = p.parse_args()
    if a.width % 32 or a.height % 32:
        p.error("width and height must be multiples of 32")
    guide = f"{a.name}_guide.mp4"
    shutil.copy(a.guide, ROOT / "ComfyUI/input" / guide)
    t0, stop, peak = time.time(), threading.Event(), {}
    threading.Thread(target=monitor, args=(stop, peak), daemon=True).start()
    pid = call(a.server + "/api/prompt", {"prompt": refine_workflow(a, guide), "client_id": str(uuid.uuid4())})["prompt_id"]
    while not (h := call(f"{a.server}/api/history/{pid}")):
        time.sleep(3)
    stop.set()
    print(json.dumps({"status": h[pid]["status"]["status_str"], "minutes": round((time.time() - t0) / 60, 1), **{k: round(v, 2) for k, v in peak.items()}}))
    for kind, info in h[pid]["status"]["messages"]:
        if kind == "execution_error":
            raise SystemExit(f"{info['node_type']}: {info['exception_message'][:2000]}")
