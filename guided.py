"""Film an orbit from a new camera height, guided by a splat that already exists.

guided.py <main orbit> <splat folder> <main orbit id> <new name> --elevation 30     (paths inside projects/)

The splat is filmed at that height first (render.py). A few of those pictures become keyframes, a few frames of the main orbit show what the
person looks like, and the whole film, buried in noise, is where the video model starts from. That fixes camera, framing and body shape, and
leaves the model to redraw the detail. It has far less to read than crossview.py, which hands it two complete videos.
"""
import argparse, json, threading, time, uuid

import numpy as np

from orbit import ROOT, call, monitor

LORAS = ROOT / "ComfyUI/models/loras"
# best first; the plain speed-up LoRA works too, so an installation without the new download keeps running
FUSION = {"full": "minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors", "lite": "minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors",
          "turbo": "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"}
SCHEDULE = 4  # the steps these LoRAs were made for; starting later in the schedule keeps more of the splat's film


def speedup():
    return next((k for k, f in FUSION.items() if (LORAS / f).exists()), "turbo")


def workflow(a):
    """a: name, keys (frame numbers), refs (pictures of the person), width, height, length, steps (of 4), seed, lora, folder with the guide."""
    n = lambda cls, **inputs: {"class_type": cls, "inputs": inputs}
    fusion = a.lora != "turbo"
    wf = {
        "unet": n("UNETLoader", unet_name="minimax_h3_ref2va_pruned_int8_convrot.safetensors", weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_int4_convrot.safetensors", type="minimax", device="default"),
        "vae": n("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
        "cross": n("LoraLoaderModelOnly", model=["unet", 0], lora_name="MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1_3500.safetensors", strength_model=0.8),
        "turbo": n("LoraLoaderModelOnly", model=["cross", 0], lora_name=FUSION[a.lora], strength_model=1.0),
        "shift": n("MiniMaxH3SigmaShift", model=["turbo", 0], shift_video=12.0, shift_audio=3.0),
        "cond": n("MiniMaxH3ReferenceToVideo", clip=["clip", 0], vae=["vae", 0], prompt="crossview", width=a.width, height=a.height, length=a.length,
                  ref_image_size="match", **{f"ref_images.ref_image_{i}": [f"ref{i}", 0] for i in range(len(a.refs))}),
        **{f"ref{i}": n("LoadImage", image=f"{r} [output]") for i, r in enumerate(a.refs)},
        "guider": n("BasicGuider", model=["shift", 0], conditioning=[f"guide{a.keys[-1]}", 0]),
        "sigmas": n("BasicScheduler", model=["shift", 0], scheduler="simple", steps=a.steps, denoise=a.steps / SCHEDULE),
        "sampler": n("KSamplerSelect", sampler_name="euler" if fusion else "res_multistep"),
        "noise": n("RandomNoise", noise_seed=a.seed),
        "sample": n("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0], sigmas=["sigmas", 0], latent_image=["cond", 1]),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "frames": n("SaveImage", images=["decode", 0], filename_prefix=f"{a.name}/frame"),
        "outvid": n("CreateVideo", images=["decode", 0], fps=24.0),
        "save": n("SaveVideo", video=["outvid", 0], filename_prefix=f"{a.name}/orbit", format="auto", codec="auto"),
    }
    before = "cond"
    for k in a.keys:
        wf[f"key{k}"] = n("LoadImage", image=f"{a.name}/key_{k:05d}.png [output]")
        wf[f"guide{k}"] = n("MiniMaxH3AddGuide", positive=[before, 0], latent=["cond", 1], vae=["vae", 0], image=[f"key{k}", 0], frame_idx=k - 1)
        before = f"guide{k}"
    if a.steps < SCHEDULE:
        wf |= {
            "film": n("LoadVideo", file=f"{a.name}/guide.mp4 [output]"),
            "filmed": n("GetVideoComponents", video=["film", 0]),
            "filmlat": n("VAEEncode", pixels=["filmed", 0], vae=["vae", 0]),
            "parts": n("LTXVSeparateAVLatent", av_latent=["cond", 1]),
            "start": n("LTXVConcatAVLatent", video_latent=["filmlat", 0], audio_latent=["parts", 1]),
        }
        wf["sample"]["inputs"]["latent_image"] = ["start", 0]
    return wf


def references(folder, count):
    """Evenly spread frames of a finished orbit, as paths inside projects/."""
    frames = sorted((ROOT / "projects" / folder).glob("frame_*.png"))
    return [f"{folder}/{frames[i].name}" for i in np.linspace(0, len(frames) - 1, count + 1).round().astype(int)[:-1]]


if __name__ == "__main__":
    import subprocess, sys
    p = argparse.ArgumentParser()
    p.add_argument("run", help="main orbit whose frames show the person, inside projects/")
    p.add_argument("splat", help="folder with splat.ply and sparse/0, inside projects/")
    p.add_argument("main", help="name of the main orbit inside that splat")
    p.add_argument("name", help="new folder inside projects/")
    p.add_argument("--elevation", type=float, required=True, help="degrees; within about 35 of a height the splat was trained on")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=1312)
    p.add_argument("--length", type=int, default=73, help="frames per turn: 73 (3 seconds) or 124 (5 seconds)")
    p.add_argument("--steps", type=int, choices=[2, 3, 4], default=3, help="2 stays close to the splat; 4 ignores its film and keeps only the keyframes")
    p.add_argument("--keys", type=int, default=9)
    p.add_argument("--refs", type=int, default=6)
    p.add_argument("--lora", choices=FUSION, default=speedup())
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--server", default="http://127.0.0.1:8188")
    a = p.parse_args()
    if a.width % 32 or a.height % 32 or a.length % 17 != 5:
        p.error("width and height must be multiples of 32, and length 17k+5")
    if a.refs > 9:
        p.error("H3 takes at most 9 reference pictures")
    t0, stop, peak = time.time(), threading.Event(), {}
    film = subprocess.run([sys.executable, ROOT / "render.py", ROOT / "projects" / a.splat, a.main, ROOT / "projects" / a.name, "--elevation", str(a.elevation),
                           "--width", str(a.width), "--height", str(a.height), "--frames", str(a.length), "--keys", str(a.keys)], check=True, capture_output=True, text=True)
    a.keys, a.refs = json.loads(film.stdout.strip().splitlines()[-1])["keys"], references(a.run, a.refs)
    threading.Thread(target=monitor, args=(stop, peak), daemon=True).start()
    pid = call(a.server + "/api/prompt", {"prompt": workflow(a), "client_id": str(uuid.uuid4())})["prompt_id"]
    while not (h := call(f"{a.server}/api/history/{pid}")):
        time.sleep(3)
    stop.set()
    print(json.dumps({"status": h[pid]["status"]["status_str"], "minutes": round((time.time() - t0) / 60, 1), **{k: round(v, 2) for k, v in peak.items()}}))
    for kind, info in h[pid]["status"]["messages"]:
        if kind == "execution_error":
            raise SystemExit(f"{info['node_type']}: {info['exception_message'][:2000]}")
