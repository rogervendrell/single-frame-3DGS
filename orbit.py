"""Submit one MiniMax H3 ORB360 orbit to a running ComfyUI server and report time and peak memory."""
import argparse, json, subprocess, threading, time, urllib.request, uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def workflow(a, prompt):
    n = lambda cls, **inputs: {"class_type": cls, "inputs": inputs}
    wf = {
        "unet": n("UNETLoader", unet_name=f"minimax_h3_ref2va_pruned_{a.model}_convrot.safetensors", weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_int4_convrot.safetensors", type="minimax", device="default"),
        "vae": n("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
        "img": n("LoadImage", image=a.image),
        "orb": n("LoraLoaderModelOnly", model=["unet", 0], lora_name="minimax_h3_orb360_step1500.safetensors", strength_model=1.0),
        "turbo": n("LoraLoaderModelOnly", model=["orb", 0], lora_name="minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors", strength_model=a.turbo),
        "shift": n("MiniMaxH3SigmaShift", model=["turbo", 0], shift_video=12.0, shift_audio=3.0),
        "cond": n("MiniMaxH3ReferenceToVideo", clip=["clip", 0], vae=["vae", 0], prompt=prompt, width=a.width,
                  height=a.height, length=a.length, ref_image_size="match", **{"ref_images.ref_image_0": ["img", 0]}),
        "guider": n("BasicGuider", model=["shift", 0], conditioning=["cond", 0]),
        "sigmas": n("BasicScheduler", model=["shift", 0], scheduler="simple", steps=a.steps, denoise=1.0),
        "sampler": n("KSamplerSelect", sampler_name="res_multistep"),
        "noise": n("RandomNoise", noise_seed=a.seed),
        "sample": n("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0],
                    sigmas=["sigmas", 0], latent_image=["cond", 1]),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "frames": n("SaveImage", images=["decode", 0], filename_prefix=f"{a.name}/frame"),
        "video": n("CreateVideo", images=["decode", 0], fps=24.0),
        "save": n("SaveVideo", video=["video", 0], filename_prefix=f"{a.name}/orbit", format="auto", codec="auto"),
    }
    if not a.turbo:
        del wf["turbo"]
        wf["shift"]["inputs"]["model"] = ["orb", 0]
    if a.grey:  # cut the person out and place them on the plain grey backdrop ORB360 was trained on
        wf |= {
            "bg": n("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors"),
            "mask": n("RemoveBackground", bg_removal_model=["bg", 0], image=["img", 0]),
            "size": n("GetImageSize", image=["img", 0]),
            "backdrop": n("EmptyImage", width=["size", 0], height=["size", 1], batch_size=1, color=0x808080),
            "cutout": n("ImageCompositeMasked", destination=["backdrop", 0], source=["img", 0], x=0, y=0,
                        resize_source=False, mask=["mask", 0]),
            "cutsave": n("SaveImage", images=["cutout", 0], filename_prefix=f"{a.name}/input_grey"),
        }
        wf["cond"]["inputs"]["ref_images.ref_image_0"] = ["cutout", 0]
    return wf


def call(url, data=None):
    req = urllib.request.Request(url, json.dumps(data).encode() if data else None, {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"ComfyUI rejected the request: {e.read().decode()[:3000]}")


def monitor(stop, peak):
    while not stop.wait(1):
        mem = {l.split(":")[0]: int(l.split()[1]) / 1e6 for l in open("/proc/meminfo")}
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
        peak["min_ram_available_gb"] = min(peak.get("min_ram_available_gb", 99), mem["MemAvailable"])
        peak["max_swap_gb"] = max(peak.get("max_swap_gb", 0), mem["SwapTotal"] - mem["SwapFree"])
        peak["max_vram_gb"] = max(peak.get("max_vram_gb", 0), int(gpu.stdout or 0) / 1024)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", help="file name inside ComfyUI/input")
    p.add_argument("--name", default="test")
    p.add_argument("--grey", action="store_true", help="remove the background first")
    p.add_argument("--prompt", help="defaults to the prompt matching --grey")
    p.add_argument("--width", type=int, default=480)
    p.add_argument("--height", type=int, default=608)
    p.add_argument("--length", type=int, default=124)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--model", choices=["int8", "int4"], default="int8", help="int4 is faster but much lower quality")
    p.add_argument("--turbo", type=float, default=1.0, help="speed-up LoRA strength; 0 disables it (then use about 20 steps)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--server", default="http://127.0.0.1:8188")
    a = p.parse_args()
    a.prompt = a.prompt or ROOT / "prompts" / ("orbit_grey_person.txt" if a.grey else "orbit_realscene_caption.txt")
    t0, stop, peak = time.time(), threading.Event(), {}
    threading.Thread(target=monitor, args=(stop, peak), daemon=True).start()
    pid = call(a.server + "/prompt", {"prompt": workflow(a, Path(a.prompt).read_text()), "client_id": str(uuid.uuid4())})["prompt_id"]
    while not (h := call(f"{a.server}/history/{pid}")):
        time.sleep(3)
    stop.set()
    status = h[pid]["status"]
    print(json.dumps({"status": status["status_str"], "minutes": round((time.time() - t0) / 60, 1), **{k: round(v, 2) for k, v in peak.items()}}))
    for kind, info in status["messages"]:
        if kind == "execution_error":
            print(info["node_type"], info["exception_type"], info["exception_message"][:2000])
            raise SystemExit(1)
