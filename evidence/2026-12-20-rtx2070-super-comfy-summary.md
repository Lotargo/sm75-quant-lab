# RTX 2070 Super · ComfyUI optimization

**English** · [Русский](2026-12-20-rtx2070-super-comfy-summary.ru.md) · [All reports](README.md)

20 December 2026 · RTX 2070 Super Mobile, 8 GiB, Turing SM75 · ComfyUI 0.47.3, PyTorch 2.13.0+cu130, comfy-kitchen 0.2.42.

## Krea 2 Turbo v4

896 × 1152, 8 steps, CFG 1, Euler / simple. Warm end-to-end job time, measured as the median of four frames in each series. W4A8 and W4A16 were tested in separate post-unlock series.

| Format | File size (GB) | Before unlock (s) | After unlock (s) | Time reduction |
|---|---:|---:|---:|---:|
| FP16 | 24.98 | 43.67 | 33.10 | 24.2% |
| INT8 ConvRot | 13.79 | 24.00 | 23.71 | 1.2% |
| W4A16 ConvRot | 7.54 | | 31.00 | |
| W4A8 ConvRot | 7.54 | | 24.57 | |
| W4A4 ConvRot | 7.54 | 16.66 | 16.21 | 2.7% |

After the UEFI unlock, FP16 GEMM throughput in the 8192² control test increased from 28.29 to 39.78 TFLOPS (40.6%). For FP16, INT8 and W4A4, all five before/after pairs per format were bitwise identical in RGB. W4A4 remains the fastest tested mode. These tests did not establish a performance gain affecting INT4/INT8 arithmetic.

[Pre-unlock report](krea2-pre-unlock-20261220-report.md) · [Paired unlock measurements](krea2-post-unlock-20261220-paired-report.md).

### W4A8 and accumulation

W4A8 confirms the expectation of performance close to INT8 ConvRot. Changing the metadata of the original W4A4 enables the INT8 compute mode in the existing loader. The original quantized weight content is preserved. This mode unpacks W4 into an intermediate INT8 representation and performs INT8 GEMM with INT32 accumulation. W4A16 unpacks weights for FP16 computation with FP32 accumulation. Unpacking introduces additional work and temporary data.

| Mode | Real Krea MLP activation (ms) | Relative RMSE against FP16 |
|---|---:|---:|
| FP16 | 57.209 | 0% |
| INT8 | 44.337 | 0.246% |
| W4A8 | 39.636 | 2.655% |
| W4A4 | 20.095 | 4.426% |

Median absolute RGB differences relative to FP16 at matching seeds were 7.84/255 for INT8, 20.19/255 for W4A16, 21.64/255 for W4A8 and 29.03/255 for W4A4. This metric describes agreement with the chosen FP16 reference. Visual quality requires a separate assessment.

W4A8 was retained in the laboratory for further testing. The experimental W4A16 model file was removed after measurement.

[W4A8](krea2-w4a8-20261220-report.md) · [W4A16](krea2-w4a16-20261220-report.md).

### W4A4 CUDA fusion

In a separate series, SwiGLU fusion and reuse of quantized activations reduced median time from 16.755 to 16.491 s (1.57%), with all five RGB pairs matching. The more aggressive ROTATE mode reduced time to 15.724 s, but changed the images at matching seeds. We excluded this mode from deployment.

[W4A4 CUDA fusion](krea2-w4a4-fused-20261220-report.md).

## Our earlier CUDA kernels

We investigated our earlier CUDA kernels for normalization, activations and INT8 GEMM, along with memory management. Our earlier resident runtime was designed to preallocate working buffers and control allocations. In an isolated test environment, we adapted RMSNorm, modulation and gated residual for Krea while preserving FP16 rounding and PyTorch's reduction order. Matrix operations continue to use existing Tensor Core GEMM implementations.

| Operation | Before (ms) | After (ms) | Equality |
|---|---:|---:|---|
| RMSNorm | 1.756 | 0.445 | Bitwise |
| RMSNorm + modulation | 2.715 | 0.516 | Bitwise |
| Gated residual | 0.829 | 0.456 | Bitwise |

At 1 MP, the end-to-end medians of separate W4A4 and INT8 series showed negligible improvement. In a profile of one warm step, the number of CUDA launches fell from 1926 to 1570, and the sum of GPU kernel durations fell from 1902.4 to 1783.5 ms (6.25%). Attention and INT4 GEMM account for 69.2% of cumulative baseline step time. Further substantial acceleration requires measurements and optimization of these operations, including handling intermediate buffers. The projected 50–100% speedup remains experimentally unconfirmed.

Further trace analysis identified 149 RAM-to-VRAM copies totaling 1.663 GB per warm step in both modes. Transfer throughput was 11.46–11.74 GB/s over PCIe 3.0 ×16. Explicit copies occupied 142–145 ms, with around 71–72% of their duration overlapping CUDA computation. This trace showed no reduction in transfer volume after adapting our earlier CUDA kernels. Transfer behavior at 2–3 MP requires a separate trace. Detailed values are available in the [CUDA kernel adaptation report](krea2-custom-kernels-20261220-report.md).

### 2–3 MP resolution and memory

| Resolution | Baseline (s) | With our kernels (s) | Baseline peak VRAM (MiB) | Peak VRAM with our kernels (MiB) | Time reduction |
|---|---:|---:|---:|---:|---:|
| 1248 × 1600 | 43.946 | 39.491 | 7630 | 7624 | 10.1% |
| 1536 × 1952 | 82.580 | 73.914 | 7365 | 7380 | 10.5% |
| 1248 × 1600, repeat | 44.410 | 39.819 | 6950 | 6947 | 10.3% |

All four image pairs, including the 896 × 1152 warm-up, were bitwise identical in RGB. PyTorch peak allocated memory was approximately 1080 MiB at 2 MP and 1611 MiB at 3 MP in both modes. Peak total VRAM usage was nearly identical. On returning to 2 MP with our CUDA kernels, active allocated memory returned to 38.9 MiB, and reserved memory decreased from 1664 to 1472 MiB. VRAM usage reported by the ComfyUI API after each job was 3310 MiB at the first 2 MP run and 3502 MiB on the repeat. This short series demonstrates the release of active intermediate tensors. Long-term memory stability remains untested.

At this stage, the complete resident arena from our earlier implementation had yet to be adapted. The experiment was retained in the laboratory. The production ComfyUI installation had no experimental CUDA patch.

[CUDA kernel adaptation, high-resolution results and telemetry](krea2-custom-kernels-20261220-report.md).

### Resident arena and exact FP16 attention on SM75

We added and tested two mechanisms separately. One reuses a resident region for intermediate tensors, while the other groups Q/K/V in FP16 attention without materializing four K/V copies. The compact arena reuses the internal DiT residual and requires only one normalization buffer. In all 28 experimental PNGs (separate 1 MP and 2–3 MP series), decoded RGB matched the paired control PNGs.

At 1 MP, the medians of three warm frames were 16.045 s with the previously adapted kernels as the control, 16.496 s with the arena, 16.233 s with attention, and 17.135 s with the compact combined version. A speedup at 1 MP was unconfirmed. The compact version reduced peak active PyTorch memory from 567.7 to 532.6 MiB at 1 MP, from 1079.6 to 1012.1 MiB at 2 MP, and from 1611.2 to 1510.0 MiB at 3 MP. After each job, the ComfyUI estimate of allocator memory in use returned to 11.7 MiB. A control profile of one step recorded a reduction in CUDA allocations from 2111 to 1971 and in kernel launches from 1570 to 1542. In one trace of the compact version, HtoD traffic fell from 1.399 to 1.059 GB. Differences in weight residency and background load require further investigation. Peak total GPU memory was approximately unchanged. End-to-end acceleration of the compact combination remains unconfirmed in this configuration.

[Resident arena, attention and memory measurements](krea2-resident-arena-sm75-20261220-report.md).

### Krea 2 weight offloading and CUDA streams

Krea 2 Turbo v4 W4A4 from F32, with our custom CUDA kernels, 8 steps and one prompt. Each cell reports the DiT weight transfers from RAM per frame in GB and end-to-end generation time in seconds. At 1 MP we report the median of three warm frames, with one matched seed each at 2 and 3 MP.

| Size | Control, 2 streams | Cache, 2 streams | Cache, 4 streams | Cache, native, 2 streams |
|---|---:|---:|---:|---:|
| 1 MP | 11.040 / 14.910 | 3.528 / 14.841 | 4.334 / 14.960 | 5.967 / 14.936 |
| 2 MP | 22.791 / 38.190 | 12.408 / 38.218 | 14.326 / 38.347 | 12.781 / 38.426 |
| 3 MP | 32.248 / 71.448 | 25.614 / 71.711 | 26.439 / 71.824 | 21.274 / 72.035 |

The test environment caches text projections and step schedules, changes weight placement priority, and allows vacant pages to be populated again. At 1 MP, traffic decreased by 68.0% with two streams. At 2 MP the reduction was 45.6%, and at 3 MP it was 34.0% with native. The native option switches the PyTorch memory allocator for the lifetime of the process. We also tested a variant that estimates memory via CUDA instead of NVML. Increasing the stream count produced no consistent time improvement. In the 1 MP warm-up trace, all four streams transferred data, with at most one concurrent HtoD copy.

All 24 RGB pairs matched byte for byte. The production settings were unaffected. [Details and limitations](krea2-weight-residency-20261220-report.md) · [Numerical results](weight-residency.json).

## VAE and video

| Test | Before (s) | After (s) | Time reduction |
|---|---:|---:|---:|
| Juggernaut XL Ragnarok, FP32 VAE → FP16 VAE | 17.288 | 10.620 | 38.6% |
| Krea 2 W4A4, `--fp16-vae` | 16.213 | 16.297 | −0.5% |
| WAN 2.2 TI2V 5B Turbo FP8, unlock, matched seed | 43.362 | 36.648 | 15.5% |

With Juggernaut, peak VRAM decreased from 7728 to 6925 MiB, and the median RGB difference was 0.126/255. Krea already used an FP16 VAE before the flag was explicitly specified, so all five RGB pairs matched. The `--fp16-vae` flag was retained in the production installation. WAN also used an FP16 VAE in the earlier run. In the matched FP8 test, KSampler time fell from 12.044 to 9.208 s and VAE time from 27.586 to 24.984 s. All 194 decoded frames across two video pairs matched in RGB. In the current WAN series, warm median end-to-end time for FP8 was 39.02 s versus 49.98 s for INT8 ConvRot, while median KSampler time was 9.39 s versus 8.22 s. Pre- and post-unlock comparison for WAN INT8 is unavailable.

[Juggernaut XL](juggernaut-xl-quant-20261220-report.md) · [WAN 2.2](wan22-post-unlock-20261220-comparison.md).

## Juggernaut XL Ragnarok quantization

We converted 689 UNet linear matrices to native INT8 ConvRot and W4A4 ConvRot. The encoders, VAE, convolutional layers and other layers were preserved in the original checkpoint. The complete file shrank from 7.105 GB to 4.950 and 3.869 GB. UNet size decreased from 5.135 GB to 2.979 and 1.898 GB.

| Mode | 1024 × 1024 (s), median of 4 frames | 1536 × 1952 (s), one matched seed | Process WDDM shared memory (MiB), 3 MP | HtoD per step (GB), 3 MP |
|---|---:|---:|---:|---:|
| FP16 | 10.406 | 196.771 | 7668 | 5.134 |
| INT8 | 11.250 | 121.873 | 5516 | 2.978 |
| W4A4 | 10.617 | 113.004 | 4517 | 1.897 |

At 1 MP, the warm UNet is already resident. Peak VRAM during UNet operation was 6676 MiB for FP16, 5236 for INT8 and 5044 for W4A4. At 3 MP, WDDM uses shared system memory even in the quantized variants, and peak PyTorch allocation is around 8.61 GiB. Reducing the weight size yielded 38.06% and 42.57% time reductions respectively. At matching seeds, INT8 is visually closer to FP16, while W4A4 noticeably changes the compositions. Both quantized files were placed in the checkpoint directory and verified in a standard ComfyUI installation. [Detailed report](juggernaut-xl-quant-20261220-report.md).

### Primary model selection

We retained Krea 2 for image generation. In our visual assessment, it reproduced details and followed the prompt more closely. At 1 MP, Juggernaut XL W4A4 has a time advantage (10.617 s versus 16.045 s for Krea 2 Turbo W4A4 with our earlier CUDA kernels). In separate 1536 × 1952 runs, Krea took 74.840 s and Juggernaut took 113.004 s. This compares two practical modes with 8 and 18 steps respectively. The 1 MP dimensions and conditions of the individual series differed. We retained SDXL as a reference for memory experiments. [Krea 2 measurements](krea2-custom-kernels-20261220-report.md).
