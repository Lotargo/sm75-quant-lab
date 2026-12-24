# WAN 2.2 · Exact self-attention on SM75

**English** · [Русский](wan22-attention-sm75-20261221.ru.md) · [All reports](README.md)

December 21, 2026 · RTX 2070 Super, 8 GiB · ComfyUI 0.47.3 · PyTorch 2.13.0+cu130 · CUDA Toolkit 13.0

Across the three pairs, we confirmed matching hashes for 12 of 12 DiT tensors, all three final latents and 259 of 259 VAE frames before encoding. After H.264 decoding, all 259 frames matched byte for byte in RGB. Both 5B videos also matched the saved results from the previous test at the same seed, pixel for pixel.

## Measurements

| Variant | Self-attention, s | Self-attention time reduction | Sampling, s | VAE, s | Complete job, s |
|---|---:|---:|---:|---:|---:|
| TI2V 5B Turbo FP8 | 2.542 → 2.447 | 3.7% | 11.090 → 10.800 | 27.570 → 26.666 | 40.942 → 40.161 |
| TI2V 5B Turbo INT8 ConvRot | 3.036 → 2.964 | 2.4% | 9.118 → 8.932 | 28.773 → 34.355 | 40.331 → 45.905 |
| I2V A14B Q4_K_S | 46.462 → 41.144 | 11.4% | 171.815 → 157.768 | 9.963 → 9.701 | 230.348 → 169.119 |

Arrows indicate the transition from standard PyTorch to the SM75 specialization. The timing columns overlap and cannot be summed. We measured dense self-attention using CUDA events after Q/K/V preparation and before the output projection, including the K layout conversion for 5B. Sampling and end-to-end times come from ComfyUI events. A14B sampling time includes model switching.

**A14B.** The 61.229 s difference in end-to-end timing includes substantial differences in caching and weight loading, so it cannot be attributed to the kernel itself. Before the first sampler, the control took 46.655 s and the cached rerun took 0.045 s. Weight-loading times also varied within sampling. The cumulative time saved on self-attention across all four steps was 5.318 s. To exclude the first step of each stage, we examined the second steps of HighNoise and LowNoise. These took 29.900 and 31.034 s in the control and 29.302 and 29.454 s in the experiment. Together, they went from 60.934 to 58.756 s, a 3.6% reduction. Each stage contributes one measured interval.

**5B.** Self-attention saved 95 and 72 ms over the four steps. Variation in VAE decoding time exceeded these differences. For INT8, the complete job took 5.574 s longer and VAE time increased by 5.582 s. The VAE ran normally in both variants. A single paired measurement is insufficient to identify the cause of the decoding time difference.

Peak GPU memory usage measured using nvidia-smi at 500 ms intervals was 7603 → 7111 MiB (FP8), 7548 → 7612 MiB (INT8) and 7459 → 7447 MiB (A14B). We observed no consistent reduction in memory usage.

## Conditions and reproducibility

We used the same castle image and text description, seed 22001, 576 × 384, batch 1, CFG 1, Euler / simple, shift 5 and four steps. VAE precision was FP16. The 5B graphs used 97 frames at 24 frames/s and wan2.2_vae. After the warm-up with seed 22000, the control ran first for FP8 and the experiment ran first for INT8. For A14B we used 65 frames at 16 frames/s, wan_2.1_vae and LightX2V for both Q4_K_S stages at weight 1. In both A14B graphs we set temporal_size to 96 to decode with a single temporal tile. The A14B reference was taken from this matched configuration, with the older temporal_size 32 graph excluded.

The microbenchmark tested six variants for seven shapes. All 42 comparisons with PyTorch yielded zero differing FP16 elements. The video tests used 128 × 128 tiles. The kernel makes K contiguous for 5B and retains the original layout for A14B. We accelerated 120 invocations per 5B video and 160 per A14B video. Text cross-attention followed its standard path.

Our conclusions are limited to this hardware, build, seeds and dimensions. The speed comparison uses one pair per model. The data are insufficient to establish a new default attention mode for all graphs.

## Standalone node validation

The historical archive for this installation contained only WanExactSM75, its wrapper and the validated CUDA library. We did not install the node into the production ComfyUI environment. The public node sources are in [ComfyUI-WAN-SM75](../nodes/ComfyUI-WAN-SM75).

The first version of the node accelerated only the first block in the UMT5 GGUF graph even though the image matched. The GGMLTensor wrapper propagated from the encoder to the already unpacked FP16 activations. After correcting the checks for tensor type and physical shape, we reran the complete FP8 graph with the standalone node. The log confirmed 120 invocations and all 97 frames matched the control. For both shapes, we tested handling an artificially introduced mismatch and returning the PyTorch result. The full INT8 and A14B runs used the measurement harness with the same CUDA kernel. Full standalone-node runs of these two graphs remain unverified.

[Measurements, hashes and microbenchmarks](wan-attention.json)

The videos in the table were retained as historical local MP4 recordings. The published evidence consists of the recorded measurements and hash comparisons.

| Video | Standard | SM75 |
|---|---|---|
| 5B FP8 | MP4 | MP4 |
| 5B INT8 | MP4 | MP4 |
| A14B | MP4 | MP4 |
