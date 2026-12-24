# Krea 2 and WAN 2.2 cloud validation

21 December 2026

[Русская версия](cloud-validation-20261221.ru.md) · [Machine-readable measurements](cloud-validation.json)

## Method

The cloud experiment tests the same ComfyUI inference path used in the local SM75 work. Google Colab and Kaggle allocated Tesla T4 GPUs (compute capability 7.5, 15,360 MiB per device). Kaggle exposed two GPUs and the jobs used GPU 0 only. The official Krea 2 Turbo experiment uses the published BF16 source, published scaled FP8, and our INT8 ConvRot and W4A4 ConvRot checkpoints converted from BF16. The exact local Turbo18plus v4 checkpoints form a separate comparison.

ComfyUI is pinned to `e99239bf30d448c613b640a05e352dfe41d3834f`, the conversion and benchmark tools to `17ddb554dc25684a397365d247133790cfce9ec1`, and the Krea 2 SM75 node to `e00a07c94c7cdf8477e3ba1b6de1e223f0a9b067`. The environment uses PyTorch 2.13.0+cu130, comfy-kitchen 0.2.42, FP16 manual cast, FP16 VAE, PyTorch attention and the same INT8 Qwen3-VL encoder within each series. CUDA library dispatch is checked in the server logs.

Image jobs at 896 × 1152 use batch 1, CFG 1, eight Euler steps, simple scheduler and four distinct seeds. The first job includes initial model loading. The median of the subsequent three jobs represents the warmed workflow. At around 2 and 3 MP, one matched seed is measured per resolution after the 1 MP series. The capture measures execution from ComfyUI's `execution_start` to `execution_success` and confirms that sampler output was not cached. Checkpoints, API graphs and decoded RGB outputs are identified by SHA-256. A kernel optimization passes the output equality criterion if the same checkpoint and seed produce identical decoded RGB results.

Each mode starts a fresh ComfyUI process. Operating-system file caches are naturally affected by preceding downloads, conversion and checksum reads; first-job measurements include these varying cache and thermal conditions. They are descriptive startup observations. Warm trials provide the main performance comparison.

The Colab T4 driver was 580.82.07 with 54.75 GB host RAM. The first Kaggle T4 worker used driver 580.178.04 and 33.66 GB host RAM. Both used the same PyTorch and ComfyUI revisions. Subsequent cloud workers record their environments separately.

## Official Krea 2 Turbo, T4

| Format | Colab first, s | Colab warm, s | Kaggle first, s | Kaggle warm, s |
|---|---:|---:|---:|---:|
| BF16 source loaded in FP16 | 156.24 | 56.22 | 173.37 | 54.53 |
| Published FP8 scaled | 107.39 | 56.04 | 110.72 | 54.99 |
| Our INT8 ConvRot | 56.85 | 41.91 | 89.08 | 41.01 |
| Our W4A4 ConvRot | 58.32 | 27.88 | 61.27 | 27.08 |

Native `convrot_w4a4` and `int8_tensorwise` are available in the CUDA backend on T4. The FP8 operations are emulated on this device. Both providers independently produced byte-identical INT8, W4A4 and encoder checkpoints from the pinned source files. All 18 matching stock images across the two providers had identical hashes of decoded RGB pixels, including the 2 MP and 3 MP W4A4 results. The actual generated PNG files were also independently decoded locally and checked against the capture hashes.

Checkpoint file sizes are 26.28 GB for BF16, 13.14 GB for scaled FP8, 13.79 GB for INT8 ConvRot and 7.54 GB for W4A4 ConvRot (decimal GB). W4A4 reduces file size by 71.30% relative to BF16.

![Quantization and first/warm job time](../charts/cloud-krea2-formats.png)

At seed 27001, BF16, scaled FP8 and INT8 retain closely similar scene composition. W4A4 changes the locomotive and building geometry while still producing a coherent scene. This single-seed visual example illustrates the distinction between quantization differences and the exact output criterion for kernel changes.

[Actual outputs from the same seed](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/cloud-krea2-quality-seed27001.png)

### Colab T4, additional SM75 kernels

| Our converted format and resolution | Native execution, s | Same weights + SM75, s | Time reduction | Exact RGB pairs |
|---|---:|---:|---:|---:|
| INT8 ConvRot, 1 MP | 41.91 | 37.14 | 11.37% | 4/4 |
| W4A4 ConvRot, 1 MP | 27.88 | 21.70 | 22.17% | 4/4 |
| W4A4 ConvRot, 2 MP (1232 × 1632) | 68.32 | 55.95 | 18.11% | 1/1 |
| W4A4 ConvRot, 3 MP (1504 × 2000) | 124.81 | 99.04 | 20.65% | 1/1 |

The complete W4A4 plus SM75 path took 21.7015 s against 56.0415 s for the published FP8 path, a 61.28% reduction in warmed end-to-end job time, or 2.58× throughput at this resolution. Conversion with native execution saved 28.1584 s, or 82% of that measured time saving, and our additional kernels saved 6.1816 s. The paired kernel-only comparisons above used identical converted weights and the quantization format comparison can yield different RGB. The first W4A4 job changed from 58.3200 to 52.7443 s, while the first INT8 job changed from 56.8517 to 73.2976 s.

The initial Linux port encountered a Python module name collision (`grouped.so` versus `grouped.py`). Renaming the CUDA libraries to `libgrouped_sm75.so`, `libedge_sm75.so` and `libblocks_sm75.so` corrected the load path. After rebuilding, all 39 synthetic FP16 comparisons passed. Server logs confirm active guarded attention and block operations, and all ten full-image pairs matched.

The first Kaggle run retained the failed initialization. Its stock measurements and image evidence are valid. A separate corrected run provides the kernel-only comparison.

### Kaggle T4, corrected Linux libraries

| Our converted format and resolution | Native execution, s | Same weights + SM75, s | Time reduction | Exact RGB pairs |
|---|---:|---:|---:|---:|
| INT8 ConvRot, 1 MP | 42.08 | 37.45 | 11.00% | 4/4 |
| W4A4 ConvRot, 1 MP | 25.95 | 22.68 | 12.61% | 4/4 |
| W4A4 ConvRot, 2 MP | 69.10 | 55.49 | 19.69% | 1/1 |
| W4A4 ConvRot, 3 MP | 124.85 | 98.55 | 21.07% | 1/1 |

The corrected independent Kaggle session repeated both control and candidate cases. All ten image pairs met the exact RGB criterion. At 2 and 3 MP, the time reductions are similar to Colab. The FP8/BF16 stock timings above came from the initial session.

All 20 outcomes in the corrected Kaggle session (ten control and ten optimized) also matched the corresponding Colab RGB hashes. This independently reproduces the optimized results across two Linux cloud workers with different NVIDIA driver versions. Kaggle's GPU telemetry spans the entire case process. W4A4 peak memory use across all three resolutions was 13,645 → 13,033 MiB. INT8 peak memory was 14,581 → 14,577 MiB. Active SM clocks (samples with GPU utilization ≥80%) for W4A4 were 825 → 750 MHz, and 615 → 570 MHz for INT8.

![SM75 kernel validation](../charts/cloud-krea2-kernels.png)

## Original local Turbo18plus v4 checkpoints

Both cloud workers restored the exact two local DiT files from a losslessly compressed private transfer and checked the complete SHA-256. No new quantization was applied to these weights.

| Checkpoint | Size, bytes | SHA-256 |
|---|---:|---|
| `Krea2Turbo18plusv4-W4A4-ConvRot-from-F32.safetensors` | 7,542,884,784 | `604ccdfc6fd287daffb3b5c19aa8ba88505b6e579196be2d22aa3d36d6fe5841` |
| `Krea2Turbo18plusv4-INT8-ConvRot.safetensors` | 13,792,143,216 | `9d5e522fe84e20ffcad4aed8a9a950055611674bafa2f522738a9ac1faba1930` |

The paired 1 MP tests use the same mountain railway prompt as the previous laptop experiment and seeds 26000, 26011, 26012 and 26013. The 2 MP and 3 MP W4A4 tests use 1248 × 1600 (seed 26001) and 1536 × 1952 (seed 26002). The main comparison uses the identical cloud encoder on both T4 providers. Its file hash is `22461556e6d87e2b86c5595f040d62e6643fbd1201523fe9716e94c688ceb9df`.

The original laptop encoder has a different file hash. Canonical tensor-by-tensor comparison found 1,183 exact tensors out of 1,217, with 32 scale tensors and two INT8 weights differing (21.5 MB of payload). This difference is retained in the main cross-cloud results so that the two providers share the same conditioning model. A separate local-encoder validation restores the laptop file byte for byte from the changed tensors and header.

| Our converted format and resolution | Colab native → SM75, s | Reduction | Kaggle native → SM75, s | Reduction | Exact pairs across both providers |
|---|---:|---:|---:|---:|---:|
| W4A4, 1 MP | 25.81 → 21.70 | 15.92% | 25.89 → 21.74 | 16.05% | 8/8 |
| W4A4, 2 MP | 67.10 → 55.32 | 17.56% | 66.70 → 54.30 | 18.59% | 2/2 |
| W4A4, 3 MP | 123.79 → 97.10 | 21.56% | 121.82 → 95.27 | 21.79% | 2/2 |
| INT8, 1 MP | 41.98 → 37.22 | 11.33% | 41.24 → 36.93 | 10.45% | 8/8 |

All 20 paired image comparisons with the exact Turbo v4 checkpoints passed within their respective cloud workers. The corresponding 20 stock and optimized outcomes also had identical hashes across Colab and Kaggle. Together with the official Turbo tests, this reproduces the kernel improvement on two model sources and two T4 sessions.

The earlier RTX 2070 Super mobile benchmark using the W4A4 v4 checkpoint produced warmed or matched results of 13.975, 35.100 and 64.165 s at 1, 2 and 3 MP with the original local encoder. In the current cloud exact-v4 W4A4 SM75 cases, the active median SM clocks were 750 MHz on Colab and 795 MHz on Kaggle. The prior laptop SM75 run recorded 1,485 MHz in active samples. The cloud instances also had an active median GPU temperature of 77 °C, while the laptop run recorded 66 °C. These measurements provide context for the slower T4 job times, with VRAM, platform and runtime differences also present.

![Exact Turbo v4 hardware comparison](../charts/cloud-turbo-v4-hardware.png)

[Exact Turbo v4 format comparison at seed 26011](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/cloud-turbo-v4-quality-seed26011.png)

The original W4A4 PNGs from this Colab T4 comparison ([stock](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/examples/cloud-t4-26011/stock.png), [SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/examples/cloud-t4-26011/krea2-sm75.png)) have the same decoded RGB SHA-256 `8bc64c933f10959961c8f2639caca863a61d98d50a104ea8962b276f10d7d2ae`.

### Byte-identical laptop pipeline on Kaggle T4

The 34 tensor payloads and original safetensors header were transferred as a 19.45 MB private delta. Restoring them produced the exact laptop encoder SHA-256 `f47bfb87df4a36ef2ab8cf635e1121bdd6b5c24c3ef80054d5b77cceb667c084`. The Qwen Image VAE file also matches the laptop SHA-256 `a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f`. The W4A4 DiT, encoder and VAE are therefore byte-identical across the two devices, and ComfyUI is at the same revision.

At 1 MP on the additional Kaggle T4 worker, warmed W4A4 changed from 24.9451 to 20.9091 s (16.18% reduction). All four stock/SM75 pairs are RGB-exact. Across the laptop and Kaggle T4, none of the four RGB hashes matched in either mode, even with the same files, prompt and seeds. The cross-device differences are identical for the stock and SM75 modes. The Windows and Linux execution environments and GPU models differ, so the exact output criterion is established within each tested environment. See [cross-device comparisons](cloud/local-kaggle-exact-pipeline.json).

[Exact weights and encoder on laptop and cloud](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/local-kaggle-exact-pipeline.png)

## NVIDIA L4 (Ada), image-only validation

Colab subsequently allocated an NVIDIA L4 (compute capability 8.9, 23,034 MiB VRAM, driver 580.82.07, 56.86 GB host RAM). This series covers image generation only. The SM75-specific extension is not loaded on this architecture, and the stock CUDA backend reports native `float8_e4m3fn`, `float8_e5m2`, `int8_tensorwise` and `convrot_w4a4`. The mixed-precision checkpoint loader uses a BF16 manual cast on L4. The BF16-source stock test below uses the same FP16 UNet argument as the first T4 series; a native BF16 check is recorded separately.

| Format | First job, s | Warm median, s |
|---|---:|---:|
| BF16 source loaded in FP16 | 82.0523 | 21.1200 |
| FP8 scaled | 64.7907 | 16.8043 |
| Our INT8 ConvRot | 30.9672 | 13.4311 |
| Our W4A4 ConvRot | 28.9715 | 9.8046 |

W4A4 also produced 2 MP and 3 MP images in 23.3937 and 39.7315 s. W4A4 reduces warm job time by 41.65% relative to scaled FP8 on this L4. The file hash of INT8 ConvRot and the encoder matched their T4 conversions. The L4 W4A4 conversion from the identical BF16 source yielded the same file size but a different payload and file hash (`bd006e2e7bbcb9230494906019a5890c4e0d6e71dace8ba1d7e788e2926c6f8e`). The exact Turbo v4 checkpoints provide the hardware comparison with byte-identical DiT files.

The L4 official cases produced different decoded RGB hashes from the T4 results. The architecture, compute dtype, backend and in the W4A4 case the independently converted weight bytes differ. The exact-kernel validation on T4 remains a paired comparison on identical weights and runtime.

Loading the BF16 source natively with `--bf16-unet` produced a first job of 110.9396 s and a warm median of 20.3735 s. The server log confirms `model weight dtype torch.bfloat16, manual cast: None`.

The exact two local Turbo v4 DiT files were restored and verified on L4 using their original SHA-256. The cloud encoder and VAE are byte-identical to the main T4 series.

| Exact Turbo v4 | First job, s | Warm median or matched measurement, s |
|---|---:|---:|
| W4A4, 1 MP | 16.9060 | 9.8790 |
| W4A4, 2 MP | after 1 MP | 23.4930 |
| W4A4, 3 MP | after 1 MP | 39.3259 |
| INT8, 1 MP | 22.0615 | 13.4413 |

The T4 and L4 exact-v4 stock images have different decoded RGB hashes on each of ten matching graph/seed cases. These are cross-architecture results. The speed at 1 MP on L4 is about 2.20× the optimized T4 throughput and 1.41× the earlier laptop W4A4 throughput. This uses our converted weights through the native Ada backend. No SM75 kernels or WAN video inference were run on L4.

[L4 official Krea outputs at a fixed seed](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/cloud-l4-krea2-quality-seed27001.png)

[Exact Turbo v4 Krea outputs on L4](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/cloud-l4-turbo-v4-quality-seed26011.png)

## WAN 2.2, Colab T4

The paired video graphs use a fixed reference image (SHA-256 `3c5da84225160ce299b5929eedd7d789f5313a82a08b483b39cb7e65a7af2eaa`), 576 × 384, batch 1, CFG 1, four Euler steps, simple scheduler and shift 5. TI2V 5B renders 97 frames at 24 fps with `wan2.2_vae`. I2V A14B renders 65 frames at 16 fps with the two Q4_K_S HighNoise and LowNoise models and the four-step LightX2V LoRAs. The source and LoRA hashes are preserved in [wan-sources.json](cloud/colab-t4-wan/wan-sources.json).

Both control and candidate use FP16 `VAEDecodeTiled`, spatial tile 768 with overlap 64, temporal overlap 8 and one temporal tile for the entire latent sequence. The temporal size is 128 for the 97-frame 5B graph and 96 for the 65-frame A14B graph. This avoids the previous temporal tile boundaries that produced contrast flashes. All 12 MP4s have been retrieved and independently decoded to verify their original captured RGB hashes.

| Model | First job stock → SM75, s | Second job stock → SM75, s | Second job reduction | Exact video pairs | Exact individual frames |
|---|---:|---:|---:|---:|---:|
| TI2V 5B FP8 | 94.78 → 102.04 | 48.05 → 44.13 | 8.14% | 0/2 | 2/194 |
| TI2V 5B INT8 ConvRot | 86.00 → 102.51 | 43.53 → 42.54 | 2.28% | 0/2 | 1/194 |
| I2V A14B Q4_K_S | 306.66 → 295.83 | 228.97 → 207.04 | 9.58% | 0/2 | 18/130 |

The second-job comparisons consist of one matched warm seed per model. The observed timings are experimental because all six video pairs differ in at least one decoded RGB frame. The mean absolute RGB channel difference over the six pairs ranges from 0.934 to 2.061 on the 0–255 scale. At the former 32-frame tile boundaries, the largest adjacent-frame mean luma change across both modes and seeds is 1.071 for FP8, 1.220 for INT8 and 0.312 for A14B. The saved frame sheets show visually similar sequences without the earlier abrupt contrast change at those boundaries. See [video hash and luma verification](cloud/wan-media-verification.json).

![WAN trial timings and output equality](../charts/cloud-wan-kernels.png)


### WAN 2.2, Kaggle T4

The same graph, pinned model files and reference image were tested on Kaggle. The independently converted WAN INT8 checkpoint has the identical file SHA-256 on Colab and Kaggle.

| Model | First job stock → SM75, s | Second job stock → SM75, s | Second job reduction | Exact video pairs | Exact individual frames |
|---|---:|---:|---:|---:|---:|
| TI2V 5B FP8 | 109.65 → 105.74 | 47.87 → 44.58 | 6.88% | 1/2 | 97/194 |
| TI2V 5B INT8 ConvRot | 99.05 → 93.77 | 43.18 → 42.47 | 1.65% | 0/2 | 0/194 |
| I2V A14B Q4_K_S | 340.63 → 330.21 | 224.81 → 200.09 | 10.99% | 0/2 | 5/130 |

The observed A14B warm improvement was reproduced. Encoded video equality was inconsistent: across both platforms, one of twelve paired videos and 123 of 1,036 individual frames matched exactly. All six pairs of matched stock videos between Colab and Kaggle have distinct decoded RGB hashes, despite the identical graph and model files. The absolute mean luma changes at the former boundaries were at most 1.231 for 5B and 0.315 for A14B on the 0–255 scale. All 24 MP4s have been retrieved and independently verified against the cloud capture hashes. The uninstrumented timing measurements are preserved, and raw tensor equality is checked separately below.

### Diagnosis at the model and VAE output boundary

The separate Colab FP8 5B diagnostic at seed 22001 recorded hashes of the DiT inputs and outputs on all four steps, final latent, all 97 float VAE frames before video creation, and decoded H.264 RGB. Two independent control runs matched at every boundary. The normal SM75 run matched all four DiT inputs and outputs, the final latent and 97/97 float VAE frames. The decoded H.264 frame hashes differed in all 97 frames. In this representative paired run the differences arise after VAE decoding, during video creation or encoding, while the actual generated frame tensors are exact. The [intermediate diagnostic record](cloud/colab-t4-wan-diagnostic/summary.json) was retrieved before Colab unexpectedly terminated the T4 session. Diagnostic timings are excluded from the performance tables.

A new private Kaggle T4 worker repeated the raw comparison at seed 22001 for all three model variants, with the same single-block VAE settings. The results are in [raw-validation-summary.json](cloud/kaggle-t4-wan-raw/raw-validation-summary.json).

| Worker and model | Exact DiT input/output steps | Exact final latent | Exact float VAE frames | Exact decoded H.264 frames |
|---|---:|---:|---:|---:|
| Colab T4 · 5B FP8 | 4/4 | 1/1 | 97/97 | 0/97 |
| Kaggle T4 · 5B FP8 | 4/4 | 1/1 | 97/97 | 1/97 |
| Kaggle T4 · 5B INT8 | 4/4 | 1/1 | 97/97 | 97/97 |
| Kaggle T4 · A14B Q4_K_S | 4/4 | 1/1 | 65/65 | 9/65 |
| **Total** | **16/16** | **4/4** | **356/356** | **107/356** |

All three Kaggle variants passed the raw model and VAE output criterion. The logs confirm 120 accelerated self-attention calls for each 5B variant and 80 per stage (160 total) for A14B, with no reported guard mismatches. The Colab representative case independently confirms the FP8 result. These traces identify post-VAE video construction or encoding as the source of the observed decoded differences in the traced pairs. The tested normal SM75 paths preserve the generated frame tensors at the specified seed and dimensions. The earlier uninstrumented timings and the separately instrumented equality checks are complementary measurements. Raw intermediate hashes were not captured for all earlier timing seeds, so the exact tensor claim is limited to the four traced pairs.

## Reproducibility and attribution

The direct quantization and repacking tools, source selection, reconstruction checks and CUDA specializations are from SM75 Quant Lab. comfy-kitchen supplies the ConvRot quantization primitives and native operators. ComfyUI supplies standard model loading, caching/offloading and graph execution. Each kernel-only comparison holds the checkpoint files fixed. Krea 2 uses our converted INT8 and W4A4 weights. WAN 5B uses the published FP8 checkpoint or our INT8 conversion of it, and WAN A14B uses the published Q4_K_S HighNoise and LowNoise weights from QuantStack. [WAN source identities](cloud/kaggle-t4-v4-wan/wan-sources.json). The T4 extension measurements use the source at the documented node revision and the tested Linux ABI adaptation.

The Linux shared library names and export/ABI flags have also been integrated into the portable build scripts for the original extension and the lab. All seven shared libraries (the standalone Krea 2 three, the lab Krea 2 three and WAN one) built for SM75 and loaded successfully in a separate Linux compile/load check using PyTorch 2.13.0+cu130 and the pinned CUTLASS revision. The check was performed on the Ada worker as a cross-compile only. Actual SM75 kernel execution was verified in the T4 inference and synthetic tests. [Portability verification](cloud/linux-portability-verification.json).

The local evidence archive preserves graphs, execution events, numerical and tensor hashes, GPU telemetry and 170 independently verified media files (146 PNG and 24 MP4). The public lab repository contains structured measurements, graphs, hashes and charts. Checkpoints, private transfer payloads, raw machine logs and media files stay outside the lab repository. No L4 video benchmark was started. Both Colab sessions have ended and the recorded active-assignment count is zero.
