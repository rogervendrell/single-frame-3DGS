#!/usr/bin/env bash
# Start the web interface and open it in the browser. Ctrl+C stops it, together with any job that is running.
cd "$(dirname "$0")" || exit 1
URL=http://localhost:${SF3DGS_PORT:-8200}
if curl -sf -o /dev/null "$URL"; then echo "Already running: $URL"; xdg-open "$URL" >/dev/null 2>&1; exit 0; fi
( for _ in $(seq 40); do curl -sf -o /dev/null "$URL" && { xdg-open "$URL" >/dev/null 2>&1; break; }; sleep 0.5; done ) &
exec env -u PYTHONPATH venv/bin/python app.py
