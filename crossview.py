"""Regenerate a finished orbit from another camera height with the CrossView LoRA.

crossview.py <orbit run> <new name> --elevation 25 --hfov 19.3
--hfov is the horizontal field of view COLMAP solved for the source orbit.
"""
import argparse, json, threading, time, uuid

from orbit import call, monitor

TURBO = {8: "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors", 4: "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors"}


def workflow(a):
    n = lambda cls, **inputs: {"class_type": cls, "inputs": inputs}
    return {
        "video": n("LoadVideo", file=f"{a.run}/orbit_00001_.mp4 [output]"),
        "src": n("GetVideoComponents", video=["video", 0]),
        "bg": n("LoadBackgroundRemovalModel", bg_removal_name="birefnet.safetensors"),
        "mask": n("RemoveBackground", bg_removal_model=["bg", 0], image=["src", 0]),
        "moge": n("LoadMoGeModel", model_name="moge_2_vitl_normal_fp16.safetensors"),
        "geo": n("MoGeInference", moge_model=["moge", 0], image=["src", 0], resolution_level=5, fov_x_degrees=a.hfov,
                 batch_size=2, force_projection=True, apply_mask=True, refine_steps=3),
        "warp": n("CrossViewWarp", frames=["src", 0], moge_geometry=["geo", 0], pivot_mask=["mask", 0], azimuth=a.azimuth,
                  elevation=a.elevation, distance=1.0, hfov=0.0, vertical_shift=0.0, depth_ratio=6.0, smooth_depth=False,
                  invert_depth=False, keep_source_aim=True, scale_smooth=a.length),
        "warpvid": n("CreateVideo", images=["warp", 0], fps=24.0),
        "warpsave": n("SaveVideo", video=["warpvid", 0], filename_prefix=f"{a.name}/warp", format="auto", codec="auto"),
    } | ({} if a.warp_only else {
        "unet": n("UNETLoader", unet_name="minimax_h3_ref2va_pruned_int8_convrot.safetensors", weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name="qwen3vl_32b_minimax_h3_int4_convrot.safetensors", type="minimax", device="default"),
        "vae": n("VAELoader", vae_name="minimax_h3_video_vae_int8_convrot.safetensors"),
        "cross": n("LoraLoaderModelOnly", model=["unet", 0], lora_name="MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1_3500.safetensors", strength_model=0.8),
        "turbo": n("LoraLoaderModelOnly", model=["cross", 0], lora_name=TURBO[a.steps], strength_model=1.0),
        "shift": n("MiniMaxH3SigmaShift", model=["turbo", 0], shift_video=12.0, shift_audio=3.0),
        "cond": n("MiniMaxH3ReferenceToVideo", clip=["clip", 0], vae=["vae", 0], prompt="crossview", width=a.width, height=a.height,
                  length=a.length, ref_image_size="match", **{"ref_videos.ref_video_0": ["src_s", 0]}),
        "src_s": n("ImageScale", image=["src", 0], upscale_method="lanczos", width=a.width, height=a.height, crop="center"),
        "warp_s": n("ImageScale", image=["warp", 0], upscale_method="lanczos", width=a.width, height=a.height, crop="center"),
        "guide": n("MiniMaxH3AddGuide", positive=["cond", 0], latent=["cond", 1], vae=["vae", 0], image=["warp_s", 0], frame_idx=0),
        "guider": n("BasicGuider", model=["shift", 0], conditioning=["guide", 0]),
        "sigmas": n("BasicScheduler", model=["shift", 0], scheduler="simple", steps=a.steps, denoise=1.0),
        "sampler": n("KSamplerSelect", sampler_name="res_multistep"),
        "noise": n("RandomNoise", noise_seed=a.seed),
        "sample": n("SamplerCustomAdvanced", noise=["noise", 0], guider=["guider", 0], sampler=["sampler", 0],
                    sigmas=["sigmas", 0], latent_image=["cond", 1]),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "frames": n("SaveImage", images=["decode", 0], filename_prefix=f"{a.name}/frame"),
        "outvid": n("CreateVideo", images=["decode", 0], fps=24.0),
        "save": n("SaveVideo", video=["outvid", 0], filename_prefix=f"{a.name}/orbit", format="auto", codec="auto"),
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("name")
    p.add_argument("--elevation", type=float, required=True, help="degrees; +30 to -20 is the reliable range")
    p.add_argument("--azimuth", type=float, default=0.0)
    p.add_argument("--hfov", type=float, required=True)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=960)
    p.add_argument("--length", type=int, default=124, help="frames of the source orbit")
    p.add_argument("--steps", type=int, choices=TURBO, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--warp-only", action="store_true", help="only write the geometry preview, which takes seconds instead of minutes")
    p.add_argument("--server", default="http://127.0.0.1:8188")
    a = p.parse_args()
    if a.width % 32 or a.height % 32:
        p.error("width and height must be multiples of 32")
    t0, stop, peak = time.time(), threading.Event(), {}
    threading.Thread(target=monitor, args=(stop, peak), daemon=True).start()
    pid = call(a.server + "/api/prompt", {"prompt": workflow(a), "client_id": str(uuid.uuid4())})["prompt_id"]
    while not (h := call(f"{a.server}/api/history/{pid}")):
        time.sleep(3)
    stop.set()
    print(json.dumps({"status": h[pid]["status"]["status_str"], "minutes": round((time.time() - t0) / 60, 1), **{k: round(v, 2) for k, v in peak.items()}}))
    for kind, info in h[pid]["status"]["messages"]:
        if kind == "execution_error":
            raise SystemExit(f"{info['node_type']}: {info['exception_message'][:2000]}")
