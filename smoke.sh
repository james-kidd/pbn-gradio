#!/bin/sh
# smoke.sh - start the app, wait until it answers over HTTP, then stop it. Exit 0 means it works.
# Run after `pip install -r requirements.txt`. CI runs this on a clean machine (the fresh-clone check).

# --- Settings
PORT="${GRADIO_SERVER_PORT:-7861}"   # port for the check; 7861 so it does not collide with a running app on 7860
WAIT=60                              # seconds to wait for the first answer

GRADIO_SERVER_PORT="$PORT" GRADIO_ANALYTICS_ENABLED=False python app.py > smoke.log 2>&1 &
pid=$!
i=0
while [ "$i" -lt "$WAIT" ]; do
  if curl -fsS -o /dev/null "http://127.0.0.1:$PORT/" 2>/dev/null; then
    echo "ok: app answered on port $PORT after ${i}s"
    kill "$pid"; exit 0
  fi
  kill -0 "$pid" 2>/dev/null || { echo "app exited early:"; cat smoke.log; exit 1; }
  i=$((i+1)); sleep 1
done
echo "no answer after ${WAIT}s:"; cat smoke.log
kill "$pid"; exit 1
