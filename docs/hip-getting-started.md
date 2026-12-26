# Basalt-HIP — Getting started on AMD HIP/ROCm

**Basalt-HIP** is the AMD HIP/ROCm fork of [Basalt](https://github.com/jesdga95/basalt). Upstream Basalt targets NVIDIA
Blackwell (`sm_120` / `sm_121`) only; this fork adds the HIP backend and shim while keeping the original CUDA paths under
`#else`. The current release is validated for **Muse Glimmer 1.5 30B NVFP4** on **RDNA4 / `gfx1201`** — specifically a
**Radeon AI PRO R9700 32 GB** — with **ROCm 10.2.0 / HIP 7.17** on Ubuntu 26.04.

The internal C++ namespace and binary names stay `basalt` for upstream compatibility. Release tags use
`v<version>-hip-r9700.<n>`.

## What is validated

| Component | Tested configuration |
| --- | --- |
| GPU | AMD Radeon AI PRO R9700 32 GB (`gfx1201`, RDNA4, 210 W cap) |
| Toolchain | ROCm 10.2.0 / HIP 7.17.26434 / Clang 24 (`~/.local/rocm`, root-free) |
| OS / host | Ubuntu 26.04, Ryzen 9 9900X, 96 GB DDR5-6000 (89.7 GiB usable) |
| Model | `Muse-Glimmer-1.5-30B-NVFP4.basalt` (official pack, 19.31 GB) |
| Modalities | Text, image input (vision encoder), DFlash 2 speculative decoding |
| Server | OpenAI + Anthropic APIs, metrics, dashboard, LAN bind with API key |
| Defaults used in benchmarks | `kv=int8`, `max-context=262144`, `max-running=6`, `vision=dynamic`, `spec=16` |
| Release | Basalt-HIP 0.11.0 · engine `c1ad92cd6` · `v0.11.0-hip-r9700.4` |

ROCm 7.14.1 / HIP 7.14 is known to build and run the same tree, but prefill is about 2.5% slower on the reference
R9700 than the ROCm 10.2 / HIP 7.17 build; use ROCm 10.2 if available.

Other upstream Basalt models and NVIDIA CUDA paths remain in the tree. They are not validated by this release on
`gfx1201`; see [docs/rocm-gfx1201.md](rocm-gfx1201.md) for historical port notes and treat the HIP support matrix there
as older than this guide.

## 1. Prerequisites

- Linux x86-64 with AVX2 (Ubuntu 24.04/26.04 recommended).
- An AMD RDNA4 GPU visible to ROCm, tested on `gfx1201` / Radeon AI PRO R9700 32 GB.
- **ROCm 10.2.0 / HIP 7.17** with the HIP runtime, `hipcc`/Clang, and `hipBLAS`/`hipBLASLt` libraries. A root-free
  prefix works; these instructions assume it is at `$HOME/.local/rocm`:

  ```bash
  export ROCM="$HOME/.local/rocm"
  export PATH="$ROCM/bin:$PATH"
  export LD_LIBRARY_PATH="$ROCM/lib:${LD_LIBRARY_PATH:-}"
  "$ROCM/bin/hipcc" --version    # expect HIP 7.17 / Clang 24
  rocminfo | grep -m1 -A2 'gfx1201'
  ```

  Install/obtain ROCm 10.2.0 from your normal AMD ROCm or TheRock distribution into that prefix. Do not point the build
  at a CUDA toolkit; this fork links HIP.
- CMake 3.30+, Ninja, GCC 13+ (C++ host compiler). `uv` is used automatically by CMake to create the server's
  `.venv` if it is not on `PATH` (or set `-DBASALT_PYTHON_ENV=OFF` and run `uv sync --locked --inexact` yourself).
- The **Muse Glimmer 1.5 30B NVFP4 pack**, `Muse-Glimmer-1.5-30B-NVFP4.basalt`, 19.31 GB (17.98 GiB).

### Get the model pack

Download the official pack from [jesdga/Muse-Glimmer-1.5-Basalt](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt)
(`Muse-Glimmer-1.5-30B-NVFP4.basalt`), or build it bit-for-bit from Meta's NVFP4 release using the converter (the
[pack guide](model-file/museglimmer.md) has the full conversion and `--verify` steps):

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 --local-dir Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant --local-dir Muse-Glimmer-1.5-30B-NVFP4-assistant
python3 tools/convert/convert.py \
  --checkpoint Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --out Muse-Glimmer-1.5-30B-NVFP4.basalt
python3 tools/convert/convert.py --verify Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --checkpoint Muse-Glimmer-1.5-30B-NVFP4 --drafter Muse-Glimmer-1.5-30B-NVFP4-assistant
```

Official pack SHA-256:

```text
81e22de281e86879333edc91f5a0b1c9e0bbd98c58f9a6da013921260cab385e  Muse-Glimmer-1.5-30B-NVFP4.basalt
```

## 2. Clone and build

```bash
git clone https://github.com/picmax/basalt-hip.git
cd basalt-hip

export ROCM="${ROCM:-$HOME/.local/rocm}"

cmake -S . -B build-hip -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_BACKEND=HIP \
  -DBASALT_HIP_ARCH=gfx1201 \
  -DBASALT_MODELS=museglimmer \
  -DCMAKE_HIP_COMPILER="$ROCM/lib/llvm/bin/clang++" \
  -DCMAKE_PREFIX_PATH="$ROCM"

ninja -C build-hip -j"$(nproc)" basalt
```

CMake writes the engine to `bin/basalt` in the source tree. Check the toolchain and binary:

```bash
LD_LIBRARY_PATH="$ROCM/lib" ./bin/basalt --version
```

To also build the Muse Glimmer parity/draft tests:

```bash
cmake -S . -B build-hip -DBUILD_TESTING=ON
ninja -C build-hip -j"$(nproc)" museglimmer_draft_test museglimmer_attn_parity
LD_LIBRARY_PATH="$ROCM/lib" ./build-hip/museglimmer_draft_test Muse-Glimmer-1.5-30B-NVFP4.basalt
LD_LIBRARY_PATH="$ROCM/lib" ./build-hip/museglimmer_attn_parity
```

`museglimmer_draft_test` should finish with `all ok`; `museglimmer_attn_parity` should report `all ok` with no `FAIL`.
Stop any running server before tests — only one engine may hold the R9700 at a time.

## 3. Run the server

The shortest path uses the sample config in `docs/hip/configs/` and a local API key file. The server requires an API key
when binding a non-loopback address (`--host 0.0.0.0`); generating one for LAN use is:

```bash
mkdir -p "$HOME/.local/state/basalt-hip"
umask 077
python3 -c 'import secrets; print(secrets.token_hex(32))' \
  > "$HOME/.local/state/basalt-hip/api-key"
chmod 600 "$HOME/.local/state/basalt-hip/api-key"
```

Edit the `model` path in a copy of the sample config, or use the portable launcher which writes the config for you:

```bash
# localhost only (default HOST=127.0.0.1)
MODEL="$PWD/models/Muse-Glimmer-1.5-30B-NVFP4.basalt" \
ROCM="$ROCM" ./scripts/serve-muse-glimmer.sh

# LAN reachable: binds 0.0.0.0 and creates/uses the API key file
HOST=0.0.0.0 MODEL="$PWD/models/Muse-Glimmer-1.5-30B-NVFP4.basalt" \
ROCM="$ROCM" ./scripts/serve-muse-glimmer.sh
```

Or run the binary directly with a config:

```bash
LD_LIBRARY_PATH="$ROCM/lib" ./bin/basalt serve \
  --config docs/hip/configs/muse-glimmer-1.5-256k.json \
  --host 127.0.0.1 --port 8080
```

For LAN access add `--host 0.0.0.0 --api-key-file "$HOME/.local/state/basalt-hip/api-key"`. The dashboard is on
`http://<host>:8080/`; `/v1/*` and `/metrics` require `Authorization: Bearer <key>` or `x-api-key: <key>`.

### Sample configs

- [muse-glimmer-1.5-256k.json](hip/configs/muse-glimmer-1.5-256k.json) — localhost, 256K context, 6 slots, int8 KV,
  dynamic vision, DFlash 2 speculative decoding (`spec: 16`).
- [muse-glimmer-1.5-256k-lan.json](hip/configs/muse-glimmer-1.5-256k-lan.json) — same model settings with
  `server.host: 0.0.0.0`; start it with `--api-key-file` as above.

For a lower-memory setup, reduce `max-context` (for example `65536`) or `max-running`; the sample uses the validated
256K / 6-slot configuration.

### Launch parameters

| Flag / config key | Default | What it does |
| --- | --- | --- |
| `--model PATH` / `models[].model` | required | The `.basalt` pack file. |
| `--alias NAME` / `models[].alias` | model name | Name reported by `/v1/models`; use `muse-glimmer-1.5` in requests. |
| `--config FILE` | — | JSON config `{"version":2,"models":[...],"server":{...}}`; command-line flags override it. |
| `--host HOST` / `server.host` | `127.0.0.1` | Listen address. Use `0.0.0.0` for LAN (requires an API key). |
| `--port PORT` / `server.port` | `8080` | HTTP listen port. |
| `--api-key-file FILE` | off | Read the API key from a `0600` file; required for non-loopback binds. `--api-key KEY` exists but exposes the key in process arguments. |
| `kv` (model config) | model default | KV cache storage: `fp16`, `fp8`, `int8`, `nvfp4` on Muse Glimmer 1.5. **`int8`** is the validated 256K setting. |
| `max-context` (model config) | model/engine default | Context window in tokens. Validated **262144** on 32 GB with `int8` KV. |
| `max-running` (model config) / `--max-running` | `1` | Concurrent request slots; validated **6** (`slots 6 × up to 262144 ctx, others queue`). |
| `vision` (model config) / `--vision` | `off` (CLI) / `dynamic` in sample | Image input mode: `off`, `dynamic` (in-engine, tested), `cpu`, or a GPU number for the sidecar encoder. |
| `spec` (model config) | `16` with the DFlash 2 drafter | Speculative verify window; `0` or `1` disables. |
| `--kv-pool on\|full\|N` | `on` | KV pool growth policy; leave `on` unless you are tuning VRAM floors. |
| `--reasoning-budget-tokens N` | unset | Cap thinking tokens per request; useful for fast chat clients. |
| `--temperature`, `--top-p`, `--top-k` | model defaults | Default sampling for requests that don't set them. |
| `--max-queue N`, `--queue-timeout S` | server defaults | Queue limits when all slots are busy. |
| `--cors-origin ORIGIN`, `--allowed-host NAME` | off | Web client CORS/host allow-listing. |

Full upstream configuration reference: [docs/configuration/index.md](configuration/index.md). HIP-specific tuning/caches
are automatic; optional switches for experiments:

- `BASALT_PRE_CACHE=0` — disable the decoded-FP8 prompt weight cache (less VRAM use, slower prefill). The cache is
  dropped automatically when the KV pool needs the card's spare memory and when the vision encoder needs VRAM.
- `BASALT_ATTN_F16=1` — force FP16 prompt attention instead of the default FP8 prompt attention (parity/debug; slower).
- `BASALT_FP8=0` — disable the FP8 prompt product path.
- `BASALT_PROMPT_PROF=1` — per-layer prompt timing; `BASALT_DRAFT_PROF=1` — drafter timing.

## 4. Smoke test the API

```bash
KEY="$HOME/.local/state/basalt-hip/api-key"

# health needs no key
curl -s http://127.0.0.1:8080/health

# OpenAI-compatible model list and chat
curl -s -H "Authorization: Bearer $(cat "$KEY")" \
  http://127.0.0.1:8080/v1/models

curl -s -H "Authorization: Bearer $(cat "$KEY")" \
  -H 'Content-Type: application/json' \
  http://127.0.0.1:8080/v1/chat/completions \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "What is 17*23? Answer with the number only."}],
    "max_tokens": 32,
    "temperature": 0
  }'
```

For image input, send an OpenAI vision message with a data URL:

```json
{"role":"user","content":[
  {"type":"text","text":"What color is this image?"},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,<BASE64>"}}
]}
```

From another machine on the LAN, replace `127.0.0.1` with the host's LAN IP and send the same `Authorization` header.

## 5. Measured performance on the reference R9700 (BetterBench 26.12.2.2)

From the Basalt-HIP 0.11.0 release (`c1ad92cd6` / `v0.11.0-hip-r9700.4`, official NVFP4 pack, int8 KV, 262,144 ctx,
spec 16, `vision=dynamic`, 3 warmup + 20 measured passes/category, temp 0.7, top_p 0.95, top_k 20, 210 W cap):

- Weighted single-stream decode: **153.4 tok/s** (8 categories; range 83.5 prose to 216.9 summarization)
- Prompt reading: **2,050 tok/s** at 1,636 tokens, **2,178** at 6,060, **2,105** at 11,950, **1,986** at 23,672,
  **1,795** at 47,084 tokens (TTFT 26.2 s at 47K)
- 8 requests at once: **159.6 tok/s** aggregate (6 server slots; 48-request sweep)
- Steady decode power: **210 W** median against a 210 W cap

These numbers are a single-reference-card data point, not a guarantee for other cards/drivers.

## 6. Notes and limitations

- `gfx1201` / Muse Glimmer 1.5 is the validated target. Other RDNA4 cards and other upstream models may work but are
  untested by this fork release; CUDA/Blackwell paths are upstream and not used here.
- ROCm's loader path is not baked into `bin/basalt` in a portable install: export `LD_LIBRARY_PATH="$ROCM/lib"` (the
  sample launcher does it for you).
- `vision=dynamic` needs spare VRAM during a request; the server releases the optional prompt weight cache and borrows
  working space automatically. If you use `BASALT_PRE_CACHE=0`, image requests have more headroom but slower prefill.
- The upstream pack and conversion tools are under their own licences (Muse Glimmer 1.5 is Apache-2.0); see the
  [pack guide](model-file/museglimmer.md) and upstream [LICENSE](../LICENSE).
