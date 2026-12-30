#!/usr/bin/env bash
# (Re)start ComfyUI in the background, local only, with a memory cap. Stop it with: systemctl --user stop sf3dgs-comfy
cd "$(dirname "$0")" && ROOT=$PWD && mkdir -p projects && cd ComfyUI || exit 1
# leave about 3.5 GB of memory for the desktop, and never fill the swap completely
read -r RAM SWAP < <(awk '/MemTotal/{r=$2} /SwapTotal/{s=$2} END{print int(r/1024), int(s/1024)}' /proc/meminfo)
systemctl --user stop sf3dgs-comfy 2>/dev/null; sleep 2; : > "$ROOT/comfy.log"  # systemd writes over the old log without emptying it
systemd-run --user --unit=sf3dgs-comfy --collect -p MemoryHigh=$((RAM - 4700))M -p MemoryMax=$((RAM - 3400))M -p MemorySwapMax=$((SWAP * 3 / 4))M -p WorkingDirectory="$PWD" \
  -p StandardOutput=file:"$ROOT/comfy.log" -p StandardError=file:"$ROOT/comfy.log" \
  ../venv/bin/python main.py --output-directory "$ROOT/projects" --listen 127.0.0.1 --port 8188 --offline --reserve-vram 1.0 --disable-all-custom-nodes --whitelist-custom-nodes ComfyUI-CrossViewWarp
for _ in $(seq 60); do curl -sf -o /dev/null http://127.0.0.1:8188/api/system_stats && echo ready && exit 0; sleep 1; done
echo "did not start; see comfy.log"; exit 1
