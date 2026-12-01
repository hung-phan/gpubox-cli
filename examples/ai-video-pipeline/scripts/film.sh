#!/bin/bash
# Run movie.py, retrying while the endpoint is busy with orphaned jobs.
# movie.py keeps clips already on disk, so a retry resumes rather than redoing work.
set -u
cd "$(dirname "$0")/.."
STORY=${1:?pass the story JSON, for example stories/my-film.json}
TOTAL=$(python3 -c "import json;print(len(json.load(open('$STORY'))['scenes']))")
OUT=$(python3 -c "import json;print(json.load(open('$STORY'))['out_dir'])")

for attempt in $(seq 1 40); do
  N=$(ls "$OUT"/clip*.mp4 2>/dev/null | wc -l)
  echo "=== attempt $attempt at $(date -u +%H:%M:%SZ) — $N/$TOTAL clips on disk ==="
  uv run --no-project --with imageio-ffmpeg python scripts/movie.py "$STORY" 2>&1
  rc=$?
  if [ $rc -eq 0 ]; then
    echo "=== film finished at $(date -u +%H:%M:%SZ) ==="
    exit 0
  fi
  echo "=== exited $rc; waiting 90 s before retry ==="
  sleep 90
done
echo "=== gave up after 40 attempts ==="
exit 1
