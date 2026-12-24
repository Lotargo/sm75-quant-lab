# Krea 2 Turbo W4A4 on 8 GiB. Weight paging and offload streams

**English** · [Русский](krea2-weight-residency-20261220-report.ru.md) · [All reports](README.md)

Computing constant inputs once and changing the placement order of weights reduced transfer volume. At 896 × 1152, the control uploaded 11.040 GB per frame and the variant with caching and two streams uploaded 3.528 GB. The time difference was 0.069 s. Increasing the resolution increased the absolute transfer volume. The proportion saved also depends on the memory remaining for weights while image tensors are being processed.

With the same cache, moving from two to four streams added 0.806 / 1.918 / 0.825 GB of transfers at 1 / 2 / 3 MP. Task times changed by +0.119 / +0.129 / +0.113 s, and observed VRAM peaks changed by +27 / +11 / +27 MiB. No speed gain is apparent. For minimal paging, two streams with cudaMallocAsync gave the best result at 1 and 2 MP in these tests. At 3 MP, the variant with two streams and the native allocator transferred the fewest weights, 21.274 GB compared with 32.248 GB in the control. Generation took 72.035 s compared with 71.448 s. These results provide no basis for changing the regular ComfyUI settings to improve speed.

## How streaming weight loading works

The engine needs the data for the current operation, working buffers and intermediate results in VRAM. Frequently used weights can remain on the card. Other weights can be supplied through CUDA as needed, overlapping transfers with the execution of preceding kernels. No network transport is required.

At the sixth warm-up step with two streams, the trace recorded HtoD copies on streams 17 and 21. With four streams, transfers took place on streams 17, 21, 25 and 29. At most one HtoD operation ran at any given time in both cases. With four streams, four 64 MiB buffers were allocated at the end of the first warm frame. Queue depth alone does not determine the available transfer bandwidth. These overlap observations apply only to one measured step at 1 MP.

## Warm tasks

We report the total volume of weight uploads from RAM to the GPU over eight DiT calls. Percentages indicate the reduction relative to the control. The last column gives the observed peak VRAM use on the entire GPU during each task. For 1 MP we use the median of the three frame peaks.

| Size | Mode | Weights per frame, GB | Reduction | Task, s | KSampler, s | GPU peak, MiB |
|---|---|---:|---:|---:|---:|---:|
| 1 MP | Control | 11.040 |  | 14.910 | 14.356 | 7535 |
| 1 MP | Cache | 3.528 | 68.0% | 14.841 | 14.273 | 7295 |
| 1 MP | Cache + native | 5.967 | 45.9% | 14.936 | 14.342 | 7049 |
| 1 MP | Cache + CUDA pressure | 4.969 | 55.0% | 14.998 | 14.422 | 7255 |
| 1 MP | Cache + 4 streams | 4.334 | 60.7% | 14.960 | 14.361 | 7322 |
| 2 MP | Control | 22.791 |  | 38.190 | 37.063 | 7343 |
| 2 MP | Cache | 12.408 | 45.6% | 38.218 | 37.064 | 7519 |
| 2 MP | Cache + native | 12.781 | 43.9% | 38.426 | 37.211 | 7045 |
| 2 MP | Cache + CUDA pressure | 14.756 | 35.3% | 38.627 | 37.496 | 7504 |
| 2 MP | Cache + 4 streams | 14.326 | 37.1% | 38.347 | 37.216 | 7530 |
| 3 MP | Control | 32.248 |  | 71.448 | 69.743 | 7055 |
| 3 MP | Cache | 25.614 | 20.6% | 71.711 | 69.957 | 7087 |
| 3 MP | Cache + native | 21.274 | 34.0% | 72.035 | 70.176 | 6940 |
| 3 MP | Cache + CUDA pressure | 27.579 | 14.5% | 71.864 | 70.161 | 6988 |
| 3 MP | Cache + 4 streams | 26.439 | 18.0% | 71.824 | 70.113 | 7114 |

The Control and Cache modes use cudaMallocAsync and the standard memory-pressure assessment. The native variant adds the `--disable-cuda-malloc` flag. The CUDA pressure variant instead uses `--disable-nvml-pressure` with cudaMallocAsync. Each additional flag was tested with caching. We did not measure either flag individually without caching in this series. Cache + 4 streams uses the standard cudaMallocAsync and NVML settings, changing only the number of offload streams relative to Cache via `--async-offload 4`.

## Overlap of copies and computation

The sixth warm-up step at 896 × 1152 was used for this analysis. We measured HtoD copies and CUDA time from the trace. The last column shows copying time when no compute kernel was executing concurrently.

| Mode | HtoD operations | HtoD, GB | Copies, ms | Concurrent with kernels, ms | Outside kernels, ms |
|---|---:|---:|---:|---:|---:|
| Control | 151 | 1.701 | 141.918 | 101.940 | 39.978 |
| Cache | 20 | 0.958 | 80.705 | 80.624 | 0.081 |
| Cache + native | 20 | 1.008 | 83.596 | 83.515 | 0.080 |
| Cache + CUDA pressure | 25 | 1.159 | 96.784 | 96.653 | 0.131 |
| Cache + 4 streams | 24 | 1.159 | 96.440 | 96.220 | 0.221 |

During profiling, PyTorch reported the registration of an external callback from another thread. The traces contain kernel and copy events. At the measured step of each mode, the sum of HtoD bytes in the trace equals the weight counter. The number of ComfyUI buffer assembly calls can differ from the number of CUDA operations because some buffers are copied in pieces. The cached variants also involve brief synchronization during equality checks.

## Validation and reproduction

We verified 30 PNGs. In 24 pairs, the graphs matched except for the filename prefix. We compared decoded RGB directly and additionally recorded SHA-256 hashes. Each task had eight DiT calls, and KSampler was never retrieved from cache.

A separate CPU test with simplified linear layers checks changes to context of identical shape, schedule changes, recovery after an injected error and rejection when a patch is present.

The historical measurements used three unpublished laboratory scripts. In that environment, the repeat procedure was to copy the Python files into a fresh sibling run directory while retaining references to earlier experiments and execute the commands below from the same ComfyUI environment. Running over existing measurement data in the original directory was blocked. These commands document the historical procedure and require the laboratory scripts, which are not distributed as part of this repository.

```powershell
python run.py BASE CACHE_UP_REFILL NATIVE_CACHE_UP_REFILL CUDA_PRESSURE_CACHE_UP_REFILL FOUR_CACHE_UP_REFILL
python summarize.py
python check_cache.py
```

## Measurement setup

December 20, 2026. Mobile RTX 2070 Super 8 GiB, driver 616.92, PyTorch 2.13.0+cu130, ComfyUI 0.47.3. We used one separate ComfyUI process per mode. The control configuration common to all modes includes our validated CUDA kernels, Dynamic VRAM and FP16 VAE. We used two offload streams by default and tested four separately. The regular ComfyUI installation was left unchanged.

The graph uses Krea2Turbo18plusv4-W4A4-ConvRot-from-F32, qwen3vl_4b-INT8-ConvRot, qwen_image_vae, Euler / simple, 8 steps, CFG 1, batch 1. All tasks use the same prompt about a railway station. We excluded the profiled warm-up with seed 26000 from the timing comparison. At 896 × 1152, the reported values are medians of three warm frames with seeds 26011, 26012 and 26013. At 1248 × 1600 and 1536 × 1952, we measured one frame each with seeds 26001 and 26002. The order was the same, while temperature and clock frequency varied. Small differences in elapsed time require repeated series.

The counter sums the size of destination GPU buffers during CPU-to-GPU weight transfers via cast_to_gathered within each DiT call, including the first step. GB is decimal. Task time covers the entire graph. The transfer byte count excludes CLIP, VAE, operations between DiT calls and any hidden page migration by the WDDM driver. To validate the counter, we use the sixth warm-up step of each mode in torch.profiler. We calculate overlap from the union of CUDA time intervals, which alone cannot establish the absence of memory contention. At each step we also recorded active and reserved tensor memory and the state of weight pages. We sampled VRAM peaks for the entire GPU via nvidia-smi at 500 ms intervals, so brief spikes may have been missed.

## Changes in the test environment

- The original tmlp and tproj modules compute the separate projections of each of the eight timestep values once, preserving the original tensor shape. For reuse, we check the actual timestep and the full schedule. We reuse results from txtfusion and txtmlp when the input context matches byte for byte. The model instance owns the cache in its separate process. Each step still computes all 28 DiT blocks.
- We place the text and timestep modules, totaling around 773 MiB, at the end of the weights' virtual address range. The large mlp.up matrices precede them. When memory is scarce, uploads of these matrices are distributed across blocks. Small, frequently invoked matrices receive higher priority.
- If CUDA reports more than 448 MiB of free memory before a step, the test environment permits the Dynamic VRAM manager to fill the model's available pages again. Allocation remains the responsibility of comfy-aimdo under its own constraints. The manager's 256 MiB reserve is preserved.
- We tested these changes together. The individual contributions of sorting, caching and refilling pages were not measured.

The prototype is limited to one fixed checkpoint without LoRA, patches, concurrent tasks or input images. During the invocation it temporarily replaces model methods and restores them in finally. In-place weight changes, prompt changes, editing and other schedules were outside this series. Concurrent sessions would require further changes.
