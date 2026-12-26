#!/usr/bin/env bash
# Basalt-HIP portable launcher for Muse Glimmer 1.5 30B NVFP4 on AMD RDNA4 (gfx1201).
#
#   scripts/serve-muse-glimmer.sh
#
# Overrides (env):
#   MODEL=$ROOT/models/Muse-Glimmer-1.5-30B-NVFP4.basalt  pack path
#   ROCM=$HOME/.local/rocm                               ROCm/HIP prefix (ROCm 10.2 / HIP 7.17)
#   HOST=127.0.0.1   PORT=8080   CTX=262144   SLOTS=6   KV=int8   VISION=dynamic   SPEC=16
#   BASALT_STATE=$HOME/.local/state/basalt-hip           config.json + api-key
#   BASALT_API_KEY_FILE=$BASALT_STATE/api-key           key file (created when HOST is non-loopback)
set -euo pipefail

ROOT="${BASALT_HIP_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
ROCM="${ROCM:-$HOME/.local/rocm}"
MODEL="${MODEL:-$ROOT/models/Muse-Glimmer-1.5-30B-NVFP4.basalt}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-262144}"
SLOTS="${SLOTS:-6}"
KV="${KV:-int8}"
VISION="${VISION:-dynamic}"
SPEC="${SPEC:-16}"
STATE="${BASALT_STATE:-$HOME/.local/state/basalt-hip}"
CONFIG="${BASALT_CONFIG:-$STATE/config.json}"
API_KEY_FILE="${BASALT_API_KEY_FILE:-$STATE/api-key}"

die() { echo "basalt-hip: $*" >&2; exit 2; }

[ -x "$ROOT/bin/basalt" ] || die "engine missing at $ROOT/bin/basalt — build with: ninja -C build-hip basalt"
[ -f "$MODEL" ] || die "model pack missing: $MODEL (set MODEL=/path/to/Muse-Glimmer-1.5-30B-NVFP4.basalt)"
mkdir -p "$STATE"

case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *)
    if [ ! -s "$API_KEY_FILE" ]; then
      (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$API_KEY_FILE")
    fi
    chmod 600 "$API_KEY_FILE"
    ;;
esac

python3 - "$MODEL" "$KV" "$HOST" "$VISION" "$CTX" "$SLOTS" "$PORT" "$SPEC" > "$CONFIG" <<'PY'
import json, sys
model, kv, host, vision, ctx, slots, port, spec = sys.argv[1:]
print(json.dumps({
    "version": 2,
    "models": [{
        "model": model,
        "alias": "muse-glimmer-1.5",
        "kv": kv,
        "max-context": int(ctx),
        "max-running": int(slots),
        "vision": vision,
        "spec": int(spec),
    }],
    "server": {"port": int(port), "host": host},
}, indent=2))
PY

args=(serve --config "$CONFIG" --host "$HOST" --port "$PORT")
case "$HOST" in
  127.0.0.1|localhost|::1) ;;
  *) args+=(--api-key-file "$API_KEY_FILE") ;;
esac

echo "Basalt-HIP · $MODEL"
echo "  rocm=$ROCM host=$HOST port=$PORT ctx=$CTX slots=$SLOTS kv=$KV vision=$VISION spec=$SPEC"
export LD_LIBRARY_PATH="$ROCM/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$ROOT/bin/basalt" "${args[@]}"
