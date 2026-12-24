# WAN 2.2 TI2V 5B Turbo · After the UEFI unlock

**English** · [Русский](wan22-post-unlock-20261220-comparison.ru.md) · [All reports](README.md)

December 20, 2026 · RTX 2070 Super, 8 GB · Windows · GSP 615.71.08 · driver 616.92 · ComfyUI 0.47.3

576 × 384, 97 frames, 24 FPS (4.04 s), 4 steps of Euler / simple, CFG 1, shift 5, image-to-video. Tiled FP16 VAE (tile size 768, temporal size 32, overlap 8). We repeated the graph from December 19, 2026, using the same castle.png input. The original graph had already been run with `--fp16-vae`. The FP8 model on Turing uses FP16 manual cast.

## Paired warm FP8 measurement, seed 22001

| Stage | Before unlock, s | After unlock, s | Time reduction |
|---|---:|---:|---:|
| Complete video | 43.36 | 36.65 | 15.5% |
| KSampler | 12.04 | 9.21 | 23.5% |
| VAE decoding | 27.59 | 24.98 | 9.4% |
| Video saving | 3.67 | 2.41 | 34.3% |

Both FP8 pairs with identical seeds (22000 and 22001) were pixel-identical when decoded to full RGB video. We validated the SHA-256 hashes of all 194 decoded frames.

## Current measurements

| Variant | First video, s | Median of two warm videos, s | KSampler, s | VAE, s | Max. temperature | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| FP8 | 77.25 | 39.02 | 9.39 | 27.16 | 65 °C | 7672 MiB |
| INT8 | 88.70 | 49.98 | 8.22 | 39.43 | 68 °C | 7717 MiB |

Sampling was faster with INT8 ConvRot. In this series, however, VAE decoding took substantially longer. The cause of the decoding time difference remains unresolved. There is no comparable INT8 ConvRot measurement from before the unlock. The first video generation also involves loading and text encoding, making its duration sensitive to the disk cache.

## Videos

| Seed | FP8 | INT8 ConvRot |
|---|---|---|
| 22000 | 77.25 s | 88.70 s |
| 22001 | 36.65 s | 56.82 s |
| 22002 | 41.40 s | 43.14 s |
