#!/usr/bin/env bash
# Install everything on this machine: ComfyUI, the warp node, Brush, Python packages and the models (about 46 GB).
# Safe to stop and re-run: finished parts are skipped, partial downloads resume.
#   ./setup.sh           everything
#   ./setup.sh code      programs and packages only
#   ./setup.sh models    models only
cd "$(dirname "$0")" || exit 1
what=${1:-all}; U=https://huggingface.co; M=ComfyUI/models
die() { echo "FAILED: $*"; exit 1; }
for t in git curl python3 tar systemd-run nvidia-smi; do command -v $t >/dev/null || die "$t is missing. See Requirements in README.md"; done

repo() { # folder, url, exact commit
  [ -d "$1/.git" ] || git clone -q "$2" "$1" || die "could not download $2"
  [ "$(git -C "$1" rev-parse HEAD)" = "$3" ] || { git -C "$1" fetch -q origin && git -C "$1" checkout -q "$3"; } || die "could not switch $1 to $3"
  echo "ok $1"
}
model() { # path under ComfyUI/models, Hugging Face repo, path in that repo
  local info size sha have
  info=$(curl -fsSL --retry 5 "$U/api/models/$2?blobs=true" | python3 -c 'import json,sys
f = next(f for f in json.load(sys.stdin)["siblings"] if f["rfilename"] == sys.argv[1]); print(f["size"], f["lfs"]["sha256"])' "$3") || { echo "FAILED (lookup) $1"; return 1; }
  read -r size sha <<< "$info"
  have=$(stat -c %s "$M/$1" 2>/dev/null || echo 0)
  if [ "$have" != "$size" ]; then
    mkdir -p "$(dirname "$M/$1")"; echo "downloading $1"
    curl -fL -sS --retry 20 --retry-all-errors -C - -o "$M/$1" "$U/$2/resolve/main/$3"
    [ "$(sha256sum "$M/$1" | cut -d' ' -f1)" = "$sha" ] || { echo "FAILED (incomplete or damaged) $1"; return 1; }
  fi
  echo "ok $1"
}

if [ "$what" != models ]; then
  repo ComfyUI https://github.com/comfyanonymous/ComfyUI.git b1236404b5548be324833da7504bf4152eface82
  repo ComfyUI/custom_nodes/ComfyUI-CrossViewWarp https://github.com/cseti007/ComfyUI-CrossViewWarp 0c6a49d6c4d636c388d983a7770a4dca31e30c08
  if [ ! -x tools/brush/brush_app ]; then
    mkdir -p tools/brush; f=brush-app-x86_64-unknown-linux-gnu.tar.xz
    curl -fL -sS --retry 5 -o tools/brush/$f https://github.com/ArthurBrussee/brush/releases/download/v0.3.0/$f || die "could not download Brush"
    echo "4f0f9a8785d1951c62df26aae247c02c5bba32b00f40b06df4e1c9b867399e20  tools/brush/$f" | sha256sum -c --quiet || die "the Brush download is damaged; delete tools/brush and retry"
    tar xJf tools/brush/$f -C tools/brush --strip-components=1 || die "could not unpack Brush"
  fi
  echo "ok Brush"
  [ -x venv/bin/python ] || python3 -m venv venv || die "could not create the Python environment (on Ubuntu: sudo apt install python3-venv)"
  echo "installing Python packages"
  env -u PYTHONPATH venv/bin/pip install -q -r requirements.txt -r ComfyUI/requirements.txt || die "Python packages"
  env -u PYTHONPATH venv/bin/python -c "import torch, pycolmap, cv2; assert torch.cuda.is_available(), 'PyTorch cannot see the graphics card; update the NVIDIA driver'; print('ok torch', torch.__version__)" || exit 1
fi

if [ "$what" != code ]; then
  [ -d ComfyUI/.git ] || die "run ./setup.sh code first"
  C=Comfy-Org/MiniMax-H3; T=lightx2v/Minimax-h3-Turbo; bad=0
  # small ones first, so that a wrong address shows up before the long downloads
  model background_removal/birefnet.safetensors Comfy-Org/BiRefNet background_removal/birefnet.safetensors || bad=1
  model geometry_estimation/moge_2_vitl_normal_fp16.safetensors Comfy-Org/MoGe geometry_estimation/moge_2_vitl_normal_fp16.safetensors || bad=1
  for f in minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors; do model loras/$f $T $f || bad=1; done
  # for orbits guided by a splat. The small version looks the same as the full one (5.2 GB), which FUSION=full ./setup.sh models adds; the page prefers it if present
  f=minimax_h3_ref2v_turbo_fusion_4step_v1.0_lite_r32_pruned_comfyui.safetensors; [ "$FUSION" = full ] && f=minimax_h3_ref2v_turbo_fusion_4step_v1.0_pruned_comfyui.safetensors
  model loras/$f lightx2v/Minimax-H3-Turbo-Fusion pruned/$f || bad=1
  f=minimax_h3_orb360_step1500.safetensors; model loras/$f MATLOWAI/MiniMax-H3-ORB360-CardSpin $f || bad=1
  f=MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1_3500.safetensors; model loras/$f Cseti/MiniMax-H3_Ref2VA-LoRA-CrossView-Warp_v1 $f || bad=1
  f=vae/minimax_h3_video_vae_int8_convrot.safetensors; model $f $C $f || bad=1
  f=qwen3vl_32b_minimax_h3_int4_convrot.safetensors; model text_encoders/$f Merserk/MiniMax-H3-INT4-ConvRot $f || bad=1
  f=diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors; model $f $C $f || bad=1
  [ $bad = 0 ] || die "some models are missing; run ./setup.sh models again"
fi
echo "ALL DONE. Start with ./start.sh"
