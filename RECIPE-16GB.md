# Recipe: Glimmer (Basalt) + Tela (MiniMax H3) + audio.cpp TTS on one 16 GB GPU

Everything below is the exact setup verified on an **RTX 5080 (16,303 MiB)**,
Linux, CUDA 13.x. Glimmer stays resident and serves requests while Tela renders
a locked 6+2 Ref2VA animation and audio.cpp synthesizes cloned speech — one
heavy GPU job at a time, queued.

## What this fork adds over upstream Basalt

Branch `release/coexist-16gb` (base `b2ffc61c`), 4 commits:

| Commit | Change | Upstream source |
|---|---|---|
| `9723371d0` | Token embedding (721 MiB) + DFlash selector tables (197 MiB) in **mapped pinned host RAM** on single-card loads (gather-only tables; VRAM fallback if allocation fails) | Adapted from https://gist.github.com/sebastienbaudry/07524e6506c03ae6483e6653f20c74c4 — ideas from upstream PRs #3654 / #3521 |
| `eb51c44df`, reverted | RoPE tables in mapped RAM — measured and reverted: the tables total **<1 MiB** at 200k (one angle per position + one freq per dim, multiplied in-kernel) and mapping cost **−22% decode** (195–210 vs 245–255 t/s, isolated by reverting only this change). Kept in history so nobody retries it | Experiment 2026-12-24 |
| `b78e38343`, `a25f61a07` | STQ prompt products on **128×256 TMA tiles** (+31% prompt read @30k measured, bit-identical output) | Cherry-picked from PR #4002: https://github.com/jesdga95/basalt/pull/4002 |
| `50239ec3e` | **KV pool budget capped to active slots** (was: backfills all spare VRAM) + **decode graphs reused across context growth** (fixed launch bound) | Adapted from upstream PR #3754 (merged) and #4160 (open) |

Result with the 3.00 pack at 300k ctx, `--spec 16`, `--vision dynamic`, `--kv nvfp4`
(the §1 hybrid pack improves free VRAM by a further ~540 MiB; see §6):
11.3 GiB weights on card (+0.9 GiB RAM), ~2.88 GiB free VRAM at load,
~2.5 GiB free after a 30k-token session — enough for Tela's minimum budget.

## 1. Model files you need

### Basalt (this fork)

| File | Source | Size |
|---|---|---:|
| `Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid.basalt` | https://huggingface.co/LoSboccacc/Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid-Basalt (community RCO-guided stitch of florian's 3.00 + 2.50 packs; verified by SHA-256: 163 STQ tensors bit-identical to the 3.00 pack, 97 to the 2.50 pack, 0 unknown) | 14,320,380,203 B |

```bash
huggingface-cli download LoSboccacc/Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid-Basalt \
  Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid.basalt
```

The unmodified florian `STQ-3.00bpw-Attn3.50.basalt` (14,878,690,804 B, sibling `.sha256` available) from
https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt also works with every command below —
it just leaves ~540 MiB less VRAM (Tela then fits unparked only to ~63–88k tokens at 300k; see §6).

### Tela — MiniMax H3 (https://github.com/sfumato-ai/tela)

Install Tela (see its README/`install.sh`), create the model layout
(`$TELA_MODELS/{diffusion_models,text_encoders,vae,latent_upscale_models}`),
then download:

```bash
export TELA_MODELS="$HOME/.tela/models"
mkdir -p "$TELA_MODELS"/{diffusion_models,text_encoders,vae,latent_upscale_models}

# Locked-recipe DiT: TriPRISM merge (INT8 convrot)
huggingface-cli download OliviaRossi/Minimax-H3-Sulphur3-10Erosmax-SingularityV2-TriPrism \
  Sulphur3_10ErosMax_SingularityV2_TriPRISM_dmad_pdmd_realism_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS/diffusion_models"   # 20,957,667,072 B

# H3-Image DiT (only needed to generate your own reference portraits)
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors \
  --local-dir "$TELA_MODELS"

# Text encoder (Blackwell NVFP4-AWQ build we run; INT8 also works, 27.1 GB)
huggingface-cli download Comfy-Org/MiniMax-H3 \
  text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  vae/minimax_h3_video_vae_int8_convrot.safetensors \
  vae/minimax_h3_audio_vae_fp32.safetensors \
  --local-dir "$TELA_MODELS"

# 2D image VAE for stills (Ostris recommended; official is the fallback)
huggingface-cli download ostris/ostris_h3_image_vae \
  ostris_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"
huggingface-cli download Comfy-Org/MiniMax-H3-Image \
  vae/minimax_h3_image_vae_fp16.safetensors \
  --local-dir "$TELA_MODELS/vae"

# Latent upscaler for the 6+2 split (place by filename):
#   latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors (690,592,672 B)
```

### audio.cpp (https://github.com/0xShug0/audio.cpp)

Build per its `docs/building.md`, then install these two GGUF packages
(families `ming3_tts` and `cohere_asr2`; see `docs/models/ming3_tts.md`):

| File | Source |
|---|---|
| `ming-3.0-tts-0.5b-q8_0.gguf` (preferred local TTS/clone, ~2.2 GiB peak) | https://huggingface.co/audio-cpp/Ming-3.0-TTS-0.5B-GGUF |
| `cohere-transcribe-2.0-nano-q8_0.gguf` (reference-transcript ASR) | https://huggingface.co/audio-cpp/audio.cpp-gguf |

## 2. Build this fork

```bash
git clone <your-fork-url> basalt-glimmer && cd basalt-glimmer
git checkout release/coexist-16gb
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBASALT_MODELS=museglimmer
cmake --build build --target basalt -j
```

## 3. Run Glimmer (Basalt, port 8012)

Direct:

```bash
./bin/basalt serve /path/to/Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid.basalt \
  --gpu 0 --kv nvfp4 --max-context 260000 --spec 16 --vision dynamic \
  --port 8012 --vram-reserve-mib 128
```

As a user service (`~/.config/systemd/user/basalt-glimmer.service`, adjust paths):

```ini
[Unit]
Description=Muse Glimmer 1.5 30B STQ-2.91bpw-RCO-Hybrid (fork: mapped embedding/selector, capped pool) - 1 slot x 260k ctx, NVFP4 KV, DFlash2 (port 8012)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=%h/basalt-glimmer
Environment=PATH=%h/basalt-glimmer/.venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=/usr/bin/env -u LD_LIBRARY_PATH %h/basalt-glimmer/bin/basalt serve %h/models/Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid.basalt --gpu 0 --kv nvfp4 --max-context 260000 --spec 16 --vision dynamic --port 8012 --vram-reserve-mib 128 --conversation-cache-mib 16384 --conversation-cache-slots 8 --conversation-cache-min-tokens 8192
Restart=on-failure
RestartSec=15
TimeoutStopSec=180

[Install]
WantedBy=default.target
```

```bash
systemctl --user daemon-reload
systemctl --user start basalt-glimmer.service
curl http://127.0.0.1:8012/health   # expect {"status":"ok","max_context":260000,"images":true,...}
```

Expected footprint: ~11.3 GiB weights on card + 0.9 GiB in RAM (mapped tables),
~2.88 GiB VRAM free at load, ~2.5 GiB after a 30k-token session (pool is capped).

## 4. Tela: reference portrait + locked Ref2VA animation

Generate a reference portrait (medium close-up — not a wide shot):

```bash
source /path/to/Tela/env.sh   # sets TELA_MODELS / TELA_ROOT / PATH
tela render --checkpoint minimax_h3_image_pruned_int8_convrot.safetensors \
  --quant dit=int8 --image-vae auto \
  --prompt @portrait.txt --size 736x1024 --seed 42 \
  --vram-budget 2260mb -o character-ref.png
```

Animate it with the locked recipe (TriPRISM, no LoRA, 6@0.92MP → 2@1080p):

```bash
tela render \
  --checkpoint Sulphur3_10ErosMax_SingularityV2_TriPRISM_dmad_pdmd_realism_int8_convrot.safetensors \
  --quant dit=int8 --lora none \
  --sampler euler --cfg 1.0 --steps 8 --shift 12/3 --spark on \
  --ref character-ref.png --size 1312x736 --frames 124 --seed 690097562185302 \
  --audio generate \
  --latent-upscaler minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors:6+2:size=1920x1088 \
  --crf 10 --pix-fmt yuv420p --prompt @anim-prompt.txt \
  --vram-budget 2260mb -o anim-1088.mp4

ffmpeg -y -i anim-1088.mp4 -vf "crop=1920:1080:0:4" \
  -c:v libx264 -preset fast -crf 10 -pix_fmt yuv420p -c:a copy \
  -movflags +faststart anim-1080p.mp4
```

`--vram-budget 2260mb` is the verified minimum (2255 MB fails; `auto` preflight
refuses below ~3 GiB free). At 2260 MB Tela auto-windows 3×56f, peaks 1.91 GiB,
~130 s for 124f. Glimmer stays live throughout — keep ≥2.3 GiB free before launching.
With Glimmer stopped, drop `--vram-budget 2260mb` for `auto` (27/50 blocks resident,
~120 s, 14.97 GiB peak).

Prompt template used for the verified run (`anim-prompt.txt`):

```text
subject_definitions: <Picture 1> is the man in the dark sweater.
summary: A calm man looks directly at the camera in a quiet studio.
retention_analysis: Preserve the face, hair, beard and clothing of <Picture 1> exactly.
detailed_description: Medium close-up shot, head and shoulders filling the frame, not a wide shot. The man holds a gentle confident gaze at the camera with subtle natural head movement, a slow blink and a slight warm smile, soft studio lighting, locked-off camera.
overall_soundscape: Quiet room tone.
non_diegetic_music: None.
```

### Freeing the whole card without losing Glimmer: sleep/wake

When a long session has grown the KV cache so far that Tela's 2,260 MiB floor no
longer fits (see §6), don't restart — park the engine. Basalt's server sleep uses
the CUDA driver's process checkpoint: the engine's GPU state (weights, graphs, KV
cache) moves to host RAM address-identical and the VRAM is released; wake restores
it in ~1 s with conversations intact. Verified on this fork: asleep = 34 MiB used
/ 15,869 MiB free, and a 4,159-token prompt resent after wake was served
4,157/4,159 tokens from cache (ttft 0.2 s vs 1.2 s cold) — no re-prefill.

```bash
curl -s -X POST http://127.0.0.1:8012/sleep -H 'Content-Type: application/json' -d '{}'  # idle only; {"status":"asleep"}
# ... Tela render with the full card free (2260mb or auto both work) ...
curl -s -X POST http://127.0.0.1:8012/wake -H 'Content-Type: application/json' -d '{}'    # {"status":"awake"}
```

Call `/sleep` between turns (a generating engine answers 409 "busy"). Use the
empty-body form around Tela: it holds the model asleep until `/wake`. (The
`{"model": NAME}` form auto-wakes on the next request — don't use that mid-render.)
Needs Linux (driver checkpoint API) and free RAM ≥ the GPU state (~12.4 GiB here).
**Workaround, not the default:** the live unit sets no idle-sleep — Glimmer stays
resident and Tela runs beside it capped at `--vram-budget 2260mb` (at 260k the fit
holds at any session length, §6). Reach for sleep only when you want the empty
card — e.g. context raised past the fit ceiling, or Tela `auto` for the ~120 s
full-speed render instead of ~130 s capped. `--idle-sleep 2` on the unit automates
the same parking ~2 s after the last request (checkpoint measured 3.2 s, wake ~2 s
on the next request); manual `POST /sleep` above is the deliberate version. Don't
chat during an `auto` render — the wake would fail against Tela's VRAM and that
request errors (the engine stays asleep).

Note on mapping the head too: `output.weight` mapped to RAM was measured and
rejected — +721 MiB VRAM but decode 255 → ~57 t/s, because the head streams
721 MiB over PCIe once per verify step (~74 ms/step). Only `token_embd` and the
DFlash selectors are mapped; sleep/wake above is a workaround, not the default.
The same was measured for the RoPE tables (mapped, then reverted): under 1 MiB
total and −22% decode. At the current 260k context, Tela @2260mb fits beside the
awake model at full session length (measured 2,336 MiB free at 253k tokens).

## 5. audio.cpp: Ming voice cloning (sentence-by-sentence)

Ming clone truncates long outputs (tail cut at ~23 words): generate
**sentence-by-sentence (≤ ~15 words each)**, concatenate, and verify by ASR
round-trip. Reference audio: trim to ~10–14 s, mono 24 kHz, with its exact
transcript (Cohere-nano via audio.cpp `cohere_asr2` works well).

```bash
# 1) transcript of the reference (for --request-option reference_text)
audiocpp_cli --task asr --family cohere_asr2 \
  --model /path/to/cohere-transcribe-2.0-nano-q8_0.gguf --backend cuda \
  --audio reference.wav --text-out reference.txt --language en

# 2) clone ONE sentence (repeat per sentence, same seed)
audiocpp_cli --task clon --family ming3_tts --backend cuda \
  --model /path/to/ming-3.0-tts-0.5b-q8_0.gguf \
  --voice-ref reference-trimmed-24k-mono.wav \
  --request-option reference_text="Exact words spoken in the reference." \
  --text "Welcome back. Tonight, we follow a signal that should never have answered." \
  --request-option language=en --request-option seed=42 \
  --out part1.wav --log

# 3) concatenate + verify
printf "file 'part1.wav'\nfile 'part2.wav'\n" > concat.txt
ffmpeg -y -f concat -safe 0 -i concat.txt -c copy cloned.wav
```

Ming peak is ~2.2 GiB — it fits in the leftover headroom beside Glimmer, but
**never run it during a Tela render** (only ~300 MiB free at Tela's peak).
Queue: Glimmer (always on) → Tela render XOR Ming clone.

## 6. VRAM budget (RTX 5080, measured)

| Resident | Used | Free |
|---|---:|---:|
| Glimmer fork @300k, spec 16, vision dynamic (fresh load) | 13,026 MiB | 2,877 MiB |
| Glimmer asleep via `POST /sleep` (checkpointed to RAM, KV preserved) | 34 MiB | 15,869 MiB |
| Glimmer fork + STQ-2.91 RCO-Hybrid pack @260k, spec 16, vision dynamic (fresh load; current live config) | 12,437 MiB | 3,466 MiB |
| …after a 30k-token session | 13,398 MiB | 2,505 MiB |
| + Tela locked Ref2VA @2260mb (peak) | 15,545 MiB | 358 MiB |
| Ming clone alone beside Glimmer | peak ~2.2 GiB delta | fits; queue vs Tela |

## 7. Optional: OpenCode provider entry

```jsonc
"lumoslocal": {
  "settings": { "baseURL": "http://127.0.0.1:8012/v1" },
  "models": {
    "muse-glimmer-iq3xxs": {
      "modelID": "Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50",
      "name": "LumosGlimmer",
      "capabilities": {
        "tools": true,
        "input": ["text", "image"],
        "output": ["text"],
        "reasoning": { "supported": true, "toggle": true,
                       "effort": ["low", "medium", "high", "xhigh", "max"] }
      },
      "limit": { "context": 260000, "output": 32768 },
      "compatibility": { "maxTokensField": "max_tokens" },
      "settings": { "baseURL": "http://127.0.0.1:8012/v1" }
    }
  }
}
```

## Notes

- **Licenses:** follow each upstream repo (Basalt pack, Tela checkpoints incl.
  the TriPRISM merge sources, audio.cpp GGUFs). This recipe documents files and
  commands only.
- **Windows:** the mapped-RAM patch was verified on Windows by the gist author;
  the full stack here was verified on Linux. Multi-GPU/split loads keep the
  VRAM copies (mapped tables are single-card only).
- **Live pack: community STQ-2.91bpw RCO-Hybrid** (LoSboccacc, stitched from florian's
  3.00 + 2.50 packs swapping the 97 most RCO-overspent tensors). Verified by SHA-256:
  163 tensors bit-identical to the 3.00 pack, 97 to the 2.50 pack, 0 unknown; gguf and
  tokenizer sections identical; all section digests valid. Quality suite smoke (21 convs
  vs BF16): KLD 0.0803, top-1 91.53%, PPL ratio 1.0916 vs the 3.00 pack's 0.0633 /
  92.53% / 1.0708 on the same slice. Measured at 260k config: filled to 253k tokens,
  free VRAM 2,336 MiB with the model awake and Tela @2260mb probe passes preflight
  (full 260k projects ≈2,311 MiB — slim ~50 MiB over the budget floor; drop to 250k
  for cushion, or 300k falls ~50 MiB short of the floor).
- **Multiple OpenCode windows:** the GPU pool stays one slot (windows queue, VRAM
  unchanged), but `--conversation-cache-mib 16384 --conversation-cache-slots 8
  --conversation-cache-min-tokens 8192` parks inactive windows' KV page-locked in RAM
  (~0.85–1.0 GiB per full 200k window) and restores it on switch. Verified: 60k and
  84k-token windows restored pp-cached in 0.6–0.7 s instead of 19–29 s cold prefills.
  (Default `--conversation-cache-mib 0` parks only one displaced conversation in RAM;
  a third window evicts it back to cold.)
- **Tela service:** the CLI workflow above needs no running `tela serve`;
  if you run the service, park its cache with `POST http://127.0.0.1:8765/free`
  before a CLI render beside Glimmer.
