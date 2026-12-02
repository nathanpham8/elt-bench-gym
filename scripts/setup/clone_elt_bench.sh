#!/usr/bin/env bash
# Get ELT-Bench at the fixed commit this project was built against. Needs internet once, no credentials.
# Goes to $ELT_BENCH_DIR, or third_party/ELT-Bench in this repo. Never changes or deletes an existing folder.
set -euo pipefail
COMMIT=3b068d5f15f64541d05fbc33a817e4b08c6bf173
URL=https://github.com/uiuc-kang-lab/ELT-Bench
REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
DIR="${ELT_BENCH_DIR:-$REPO/third_party/ELT-Bench}"
if [ -e "$DIR" ]; then
  HAVE="$(git -C "$DIR" rev-parse HEAD 2>/dev/null || echo none)"
  [ "$HAVE" = "$COMMIT" ] || { echo "$DIR exists but is at $HAVE, not $COMMIT. Move it away and run again." >&2; exit 1; }
  echo "Already there: $DIR at $COMMIT"; exit 0
fi
TMP="$DIR.partial.$$"; mkdir -p "$TMP"
git -C "$TMP" init -q
git -C "$TMP" fetch -q --depth 1 "$URL" "$COMMIT"
git -C "$TMP" -c advice.detachedHead=false checkout -q FETCH_HEAD
mv "$TMP" "$DIR"
echo "Cloned ELT-Bench at $COMMIT to $DIR"
