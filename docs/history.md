# Image and video generation on an 8 GiB Turing GPU

**English** · [Русский](history.ru.md) · [Overview](../README.md) · [All experiments](../evidence/README.md) · [Reproduction guide](reproduce.md)

10–21 December 2026 · Local workstation: GeForce RTX 2070 Super Mobile, 8 GiB VRAM, SM75 · Windows 11 · PCIe 3.0 ×16 · driver 616.92 · ComfyUI 0.47.3 · PyTorch 2.13.0+cu130 · comfy-kitchen 0.2.42. Later validation: Linux, Tesla T4 and NVIDIA L4.

Why did a smaller GGUF sometimes take longer to generate an image than a larger safetensors checkpoint? We followed that question from the file loader to the GPU kernels. We measured the time until the first image, the cost of repeating a job, and the changes in the image itself.

**W4A4 ConvRot gave us the shortest warm Krea 2 time in the format comparison.** INT8 ConvRot tracked the FP16 reference more closely. Starting from the original BF16 Moody weights improved W4A4 reconstruction without a measurable speed penalty. Later we held the weights fixed and optimized attention, saving another 8.4–11.9% of full job time in a separate Turbo series. All tested image pairs in that series matched pixel for pixel.

We used four different checks. Reconstruction error measures the weights. Output error measures how a layer behaves on recorded inputs. Visual inspection captures what we notice in a pair of images. Pixel and tensor hashes test exact equality. We required equality when changing CUDA execution with fixed weights. When changing the weights themselves we measured the differences.

## 10 December · First FP16 tests

The built-in ComfyUI flag `--fast fp16_accumulation` reduced the warm median on Moody from 39.159 to 31.011 s across three seeds (20.8%). Some image details changed. The FP16 matrix multiplication test ran 1.76× as fast at 4096² and 1.44× at 8192². This first experiment changed accumulation in software.

With the flag held constant, Prefer Maximum Performance and `CUDA_DEVICE_MAX_CONNECTIONS=32` gave 30.829 and 31.081 s against 30.271 s in their control series. Temperature drift makes those differences hard to interpret. NVAPI rejected the Force P2 State change, so we have no result for that setting.

[FP16 accumulation](../evidence/fp16-accumulation.json) · [Driver settings](../evidence/driver-settings.json)

## 20 December · Where the GGUF time went

In this setup ComfyUI logged `manual cast: torch.float16` for FP8. We started checking which matrix operations actually ran on SM75. A file can hold fewer bits per weight while still requiring conversion each time a layer runs.

For Krea 2 Turbo v4 the Q8_CR conversion took 104.34 s. The CPU retry for Q4_CR_L took 416.57 s. We warmed up for four steps, then ran two eight-step jobs per completed format at 896 × 1152, Euler/simple, CFG 1, with the same prompt and seeds.

| Representation | Warm job median (s) | KSampler median (s) |
|---|---:|---:|
| FP16-labelled safetensors* | 47.552 | 46.821 |
| Q8_0 GGUF | 45.206 | 44.460 |
| Q2_K GGUF | 45.797 | 45.111 |
| Q8_CR GGUF | 25.279 | 24.490 |
| Q4_CR_L GGUF | Series stopped after warm-up | 601.362 during warm-up only |

![Early GGUF series, two warm jobs per completed format](../charts/early-gguf.png)

The FP16-labelled source also contains 0.665 GB of FP8 tensors. Q8_CR could use native INT8 operations. We saw little difference between Q2_K and Q8_0 despite their very different file sizes. Q4_CR_L took 636.552 s just to finish the four-step job. We recomputed the packed weights on CPU and verified 7,539,153,200 payload bytes across 256 quantized matrices, scales and untouched tensors. Every byte matched. The slowdown remains unexplained. This file requested W4A8 execution, so its timing tells us little about native W4A4.

[Conversion times](../evidence/q8cr-conversion.json) · [Jobs](../evidence/gguf-benchmark.json) · [Q4 verification](../evidence/q4-verification.json)

### Keeping the same INT8 weights in safetensors

We converted Moody v4 and BackTo2K from scaled FP8, WAN 2.2 TI2V 5B from FP8 E5M2, and Turbo from its FP16-labelled source. The Krea variants each had 256 selected linear matrices, WAN had 306. Our repacker moved INT8 codes, FP32 scales and ConvRot layout information from Q8_CR GGUF into native ComfyUI safetensors with `comfy_quant` metadata. We verified all four payloads by hash. Repacking required no further quantization. The resulting diffusion models were about 13.79 GB each for Krea and 5.01 GB for WAN.

We kept noticing a pause before sampling with GGUF. With the native `UNETLoader`, ComfyUI reused the prepared model more consistently in our sessions. That mattered when switching models and starting a batch of images. Q8_CR already had access to the fast matrix path.

| Interactive run | First or after switch (s) | Next (s) | Steps |
|---|---:|---:|---:|
| Moody Q8_CR GGUF | 55.495 | 42.047 | 12 |
| BackTo2K Q8_CR GGUF | 55.417 | 42.598 | 12 |
| BackTo2K Q8_CR GGUF | | 28.592 | 8 |
| Moody INT8 ConvRot safetensors | 41.700 | 28.569 | 8 |
| BackTo2K INT8 ConvRot safetensors | 42.445 | 30.032 | 8 |
| BackTo2K with INT8 encoder | 33.329 | 28.565 | 8 |

The eight-step warm times were close. Prompts, seeds, encoders and cache state varied. Comparing a twelve-step job with an eight-step job would overstate what repacking saved. To isolate the container effect we would need paired timings of loading, text encoding, the first step and the remaining steps with identical weights and cache state.

[Interactive observations](../evidence/ui-observations.json) · [Conversions](../evidence/model-conversion.json) · [Payload checks](../evidence/native-repack.json)

### Encoder, VAE and TensorRT

We converted 252 language matrices of the Qwen3-VL 4B scaled FP8 encoder to native INT8 ConvRot. The 5.247 GB result kept 461 tensors unchanged, including 315 vision tensors. We verified all payloads by SHA-256 and matched the sampled integer codes. A real four-step workflow with text and a 256 × 256 reference produced a 512 × 512 image in 10.437 s. We continued loading LoRAs through the usual model path.

For the Qwen Image VAE, FP16 decoding at 896 × 1152 took 0.373 s. Channels-last took 0.388 s, used less peak allocated memory and changed numerical output. Activation conversions absorbed the local gains of selected INT8 convolutions. We kept FP16.

With calibrated activations and fused INT8 operations, TensorRT reduced the median for one Krea SwiGLU MLP from 40.49 to 38.52 ms, with about 2% relative error on held-out inputs. After integrating all MLPs the two warm jobs had a median of 25.79 s against 24.00 s for native INT8. We kept the native path.

[Encoder](../evidence/encoder.json) · [VAE](../evidence/qwen-vae.json) · [TensorRT MLP](../evidence/tensorrt-mlp.json) · [Full jobs](../evidence/tensorrt-renders.json)

<a id="source-precision"></a>

### How much did the source weights matter?

Our first Moody W4A4 used the rotated INT8 weights we already had. We packed those into four bits without rotating again. On a recorded Krea activation the MLP fell from 39.210 to 21.988 ms. Median warm generation fell from 24.821 to 17.346 s. File size fell from 13.79 to 7.54 GB with unquantized parameters stored in FP32.

We then obtained the 26.280 GB BF16 source of Moody Krea 2 Mix v4.0, model version 3118002. We calculated the scales in FP32 and quantized directly to W4A4. This avoided going through scaled FP8 and INT8. We compared both reconstructions with the BF16 weights and computed the reference MLP output in FP32.

| Moody v4, eight steps | Via INT8 | Direct from BF16 |
|---|---:|---:|
| First run (s) | 23.761 | 26.224 |
| Median of three warm runs (s) | 17.346 | 17.336 |
| Relative weight L2 error | 17.088% | 16.541% |
| Median relative MLP error | 4.913% | 4.683% |

![W4A4 weights and first MLP output compared against the reference](../charts/source-precision.png)

Reconstruction error fell in all 256 matrices. The aggregate drop was 0.547 percentage points (3.20% relative). Across eight recorded inputs, median MLP error fell by 4.68% relative. The warm timing excludes the first run and the prompt change.

**What we saw in the images.** In side-by-side comparisons, our INT8 results looked very close to the higher-precision reference. We could see some loss of detail at W4A4, yet we preferred the direct BF16-derived W4A4 images to the earlier distributed Moody INT8 version. This is our visual judgment. The numerical comparison above covers the two W4A4 routes. We have no equivalent error measurement for the original distributed INT8 file.

[Weight errors](../evidence/bf16-weight-errors.json) · [MLP errors](../evidence/bf16-mlp-errors.json) · [INT8 and early W4A4](../evidence/moody-w4a4-via-int8-renders.json) · [Direct conversion](../evidence/bf16-renders.json) · [MLP timings](../evidence/w4a4-mlp.json)

**The F32 check.** We also compared Krea 2 Turbo F32 with its FP16 counterpart. All 12,155,092,992 FP32 values survived a round trip through FP16 exactly, and all 664,980,044 FP8 values matched. This particular F32 file carried no extra precision. First jobs took 140.724 s for F32, 34.415 s for INT8 and 23.356 s for W4A4. The two-run warm medians were 24.943 s for INT8 and 17.057 s for W4A4.

We now check the values behind a precision label. Moody and Turbo reached similar W4A4 timings on comparable graphs. The converter targets a checked architecture, and new model layouts need their own tests.

[F32 precision check](../evidence/f32-precision.json) · [F32 series](../evidence/f32-renders.json)

### First images and the driver unlock

We ran each representation in a fresh ComfyUI process before and after the driver experiment. Both series used seeds 26000–26004, 896 × 1152, eight Euler/simple steps, CFG 1, batch size 1 and Qwen3-VL INT8. We timed the first job including model preparation, excluded server startup and kept the OS disk cache. The next four jobs reused text conditioning. Their median is the warm time.

| Turbo v4 | GB | First before (s) | Warm before (s) | First after (s) | Warm after (s) | Warm reduction |
|---|---:|---:|---:|---:|---:|---:|
| FP16* | 24.98 | 61.229 | 43.670 | 48.313 | 33.102 | 24.2% |
| INT8 ConvRot | 13.79 | 36.052 | 24.005 | 32.603 | 23.712 | 1.2% |
| W4A4 ConvRot | 7.54 | 24.136 | 16.657 | 24.379 | 16.213 | 2.7% |

The FP16* file contained 24.31 GB of F16 and 0.665 GB of FP8 E4M3. Before changing the driver, W4A4 was 2.54× as fast for the first image and 2.62× as fast after warm-up as this reference.

![First and warm runs before the driver experiment](../charts/cold-warm.png)

We tested the third-party `nv-uefi-unlocker` separately from the ComfyUI accumulation flag. For the FP16 GEMM microbenchmark we measured Legacy RM, then GSP without the unlock and GSP with it, all on driver 616.92.

| Matrix | Legacy RM (TFLOPS) | GSP (TFLOPS) | GSP + unlock (TFLOPS) | Gain over GSP |
|---|---:|---:|---:|---:|
| 4096² | 27.808 | 28.335 | 38.945 | 37.4% |
| 8192² | 29.000 | 28.286 | 39.776 | 40.6% |

With explicit FP16 accumulation the same GSP comparison was very different. At 4096² throughput went from 49.032 to 41.757 TFLOPS and at 8192² from 40.623 to 40.678. The gain depended on the computation mode.

![Two different controls for GEMM throughput and end-to-end time](../charts/driver-unlock.png)

We only have complete image series for Legacy RM before and GSP after the unlock. We cannot isolate the unlock's contribution to the full workflow. All 15 before/after RGB pairs matched within each format. The warm FP16 job saved 10.57 s, yet even **pre-unlock INT8 and W4A4 beat post-unlock FP16**. Under the new configuration, INT8 took 28.4% less time and W4A4 took 51.0% less time than FP16. W4A4's first run actually grew by 0.243 s. Isolating a change in INT4 or INT8 throughput would require separate integer matrix tests.

[Before](../evidence/krea2-pre-unlock-20261220-report.md) · [Paired study](../evidence/krea2-post-unlock-20261220-paired-report.md) · [GEMM and job data](../evidence/driver-pairs.json)

### The same four-bit weights with different activations

We kept the packed weights and scales constant. W4A8 expands the weights into INT8 and uses INT8 matrix multiplication with INT32 accumulation. W4A16 expands them into FP16. W4A4 uses the native INT4 path. All three files occupy 7.54 GB.

| Execution | GB | First run (s) | Warm median (s) | MLP relative RMSE vs FP16 |
|---|---:|---:|---:|---:|
| FP16 | 24.98 | 48.313 | 33.102 | 0% |
| INT8 | 13.79 | 32.603 | 23.712 | 0.246% |
| W4A16 | 7.54 | 36.01 | 31.00 | 2.65% in separate test |
| W4A8 | 7.54 | 29.783 | 24.575 | 2.655% |
| W4A4 | 7.54 | 24.379 | 16.213 | 4.426% |

We added W4A8 and W4A16 in separate sessions after the unlock. In the W4A8 microbenchmark, the MLP took 57.209 ms in FP16, 44.337 in INT8, 39.636 in W4A8 and 20.095 in W4A4. We chose W4A4 for speed and INT8 when closeness to the reference mattered more.

A separate CUDA experiment reused the quantized activation across projections and fused the SwiGLU activation and multiplication. The median fell from 16.755 to 16.491 s (1.57%). All five RGB pairs matched. A more aggressive rotation kernel reached 15.724 s, but every pair changed. We rejected that variant.

[W4A8](../evidence/krea2-w4a8-20261220-report.md) · [W4A16](../evidence/krea2-w4a16-20261220-report.md) · [W4A4 fusion](../evidence/krea2-w4a4-fused-20261220-report.md)

### VAE precision, SDXL and WAN

On Juggernaut XL Ragnarok, moving the VAE from FP32 to FP16 reduced the median from 17.288 to 10.620 s with a small RGB difference of 0.126/255. Krea already used FP16 for the VAE. Setting it explicitly left all five images identical and changed the median from 16.213 to 16.297 s.

We also quantized 689 linear matrices in the Juggernaut UNet, keeping the encoders, convolutions and VAE intact.

| Juggernaut XL, 18 steps | File (GB) | 1024 × 1024, four warm jobs (s) | 1536 × 1952, one pair per variant (s) |
|---|---:|---:|---:|
| FP16 | 7.105 | 10.406 | 196.771 |
| INT8 | 4.950 | 11.250 | 121.873 |
| W4A4 | 3.869 | 10.617 | 113.004 |

At 1 MP the UNet already stayed resident. At 3 MP the workload spilled into WDDM shared memory even after quantization. Smaller weights helped there. INT8 stayed closer to FP16, while W4A4 sometimes changed the composition. We preferred Krea 2's detail and prompt adherence in our own images.

For WAN 2.2 TI2V 5B Turbo FP8 we repeated an earlier image-to-video job with the same seed after the driver change. Both runs already used FP16 VAE. The full job fell from 43.362 to 36.648 s, KSampler from 12.044 to 9.208 s and VAE from 27.586 to 24.984 s. Across two seed pairs all 194 decoded frames matched. We had no equivalent pre-unlock INT8 video control.

[SDXL](../evidence/juggernaut-xl-quant-20261220-report.md) · [WAN driver comparison](../evidence/wan22-post-unlock-20261220-comparison.md) · [VAE and other results](../evidence/2026-12-20-rtx2070-super-comfy-summary.md)

### Our CUDA kernels and buffer reuse

We adapted our earlier work on RMSNorm, modulation, gated residuals and intermediate buffers. Matching PyTorch's reduction order and FP16 rounding was essential. RMSNorm went from 1.756 to 0.445 ms, normalization with modulation from 2.715 to 0.516 ms, and gated residual from 0.829 to 0.456 ms. A warm step dropped from 1,926 to 1,570 CUDA launches and from 1,902.4 to 1,783.5 ms of summed kernel time. At 1 MP the full series showed little improvement. At 2 and 3 MP we measured about 10% shorter jobs with identical pixels.

In the next experiment we reserved a buffer once per sampling pass and reused views across blocks. With the compact arena and an early grouped attention implementation, peak active PyTorch allocations fell from 567.7 to 532.6 MiB at 1 MP, 1,079.6 to 1,012.1 at 2 MP and 1,611.2 to 1,510.0 at 3 MP. Whole-card VRAM stayed similar. All 28 RGB pairs matched. The 1 MP warm medians were 16.045 s with the earlier kernels, 16.496 s with the arena, 16.233 s with grouped attention and 17.135 s with both in the compact version.

[Custom CUDA kernels](../evidence/krea2-custom-kernels-20261220-report.md) · [Resident buffers](../evidence/krea2-resident-arena-sm75-20261220-report.md)

### Can we save time by transferring fewer weights?

In the earlier kernel trace, one warm step moved 1.663 GB at about 11.5 GB/s over PCIe. Roughly 71–72% of that copy time overlapped GPU computation. In the separate caching experiment, both conditions already use our W4A4 checkpoint and validated CUDA kernels. We cached text and time projections, adjusted weight placement and let the memory manager refill available pages. At 1 and 2 MP the two-stream cache cut measured DiT weight uploads from 11.040 to 3.528 GB and from 22.791 to 12.408 GB per image. At 3 MP the cache with the native allocator reduced the measured uploads from 32.248 to 21.274 GB.

![Weight traffic dropped substantially with little change in total time](../charts/residency.png)

At 1 MP we saved 68% of transfers but only 0.069 s per job. Four streams gave no consistent speedup. In the profiled step, at most one host-to-device copy ran at any instant. All 24 RGB pairs matched. We kept the standard offload settings.

[Weight residency and CUDA streams](../evidence/krea2-weight-residency-20261220-report.md)

## 21 December · Exact Krea 2 attention

Krea 2 shares 12 key/value heads among 48 query heads. The previous implementation physically replicated keys and values. Our CUDA kernel indexes the shared heads directly in 128 × 128 tiles. We preserved key reduction order and scaling. We checked three ways to fuse RMSNorm and RoPE. Only one reproduced the original rounding for both Q and K. We also fused sigmoid with gate multiplication.

| Resolution | Control (s) | SM75 (s) | Time saved | Attention blocks, before → after (s) |
|---|---:|---:|---:|---:|
| 896 × 1152 | 15.249 | 13.975 | 8.4% | 9.240 → 8.009 |
| 1248 × 1600 | 39.107 | 35.100 | 10.2% | 27.864 → 24.218 |
| 1536 × 1952 | 72.840 | 64.165 | 11.9% | 55.961 → 47.434 |

Both processes used Turbo W4A4 derived from F32, our earlier normalization and residual kernels and standard weight offload. At 1 MP we took the median of three warm pairs. At 2 and 3 MP we ran one pair each. Including warm-up, we recorded 1,344 calls, six identical RGB pairs and 48 matching DiT output hashes. Rebuilding the libraries reproduced the measured machine instructions and the test image.

![Full generation time at 1, 2 and 3 MP](../charts/krea-attention.png)

### Moody v4, LoRA and Edit

In the next series we disabled the earlier normalization and residual kernels in both processes. For Create we used PureLens and Realism Engine v3.1. We verified that the two LoRAs changed the image when enabled. Edit used General Edit v2 with a reference image of a locomotive. It required a shared additive FP16 attention bias with `ref_boost=4` and 8,545 tokens.

| 896 × 1152 | Stock (s) | SM75 (s) |
|---|---:|---:|
| Moody W4A4, first run | 22.439 | 26.155 |
| Moody W4A4 | 16.447 | 15.701 |
| Moody W4A4 + two LoRAs, seed 27001 | 23.801 | 22.152 |
| Moody W4A4 + two LoRAs, seed 27003 | 23.448 | 20.601 |
| Moody W4A4 Edit | 70.512 | 60.652 |
| Moody INT8 | 33.730 | 31.414 |
| Moody INT8 + two LoRAs | 36.495 | 32.557 |
| BackTo2K INT8 Edit | 92.415 | 83.365 |

All eight RGB pairs and 64 intermediate hashes matched over 1,792 calls. After installation, two additional LoRA and Edit checks in ComfyUI reproduced the reference images. The first run includes a one-time equivalence check and the two processes started at different temperatures. The extension skips unsupported configurations and falls back on a failed equality check.

![Cold run and seven subsequent scenarios with and without the extension](../charts/moody-edit-lora.png)

[Turbo attention](../evidence/krea2-exact-attention-sm75-20261221.md) · [Moody and Edit](../evidence/krea2-moody-sm75-20261221.md)

### Direct Moody INT8 and guarded block kernels

Direct INT8 conversion from the Moody v4 BF16 source reduced relative L2 reconstruction error from 3.7475% to 0.8998% on 768 sampled rows across all 256 matrices. For BackTo2K we restored 224 scalar-scaled FP8 matrices in FP32 before quantizing 256 linear matrices directly to W4A4, and the public converter reproduced the resulting tensor payload exactly.

We then integrated guarded FP16 block normalization, modulation and residual kernels into the automatic extension alongside exact grouped attention. Across the synthetic and runtime verification checks, all eligible operations matched PyTorch exactly before accelerating calls.

[Moody INT8 source check](../evidence/moody-int8-source-errors.json) · [BackTo2K converter check](../evidence/backto2k-converter-verification.json) · [Block operation checks](../evidence/krea-block-probe.json)

### WAN 2.2 self-attention

WAN uses equal numbers of Q, K and V heads. Six variants on seven tensor shapes yielded 42 exact matches. We selected 128 × 128 tiles with compact K storage on 5B and the original K/V layout on A14B. Text cross-attention stayed unchanged.

| Workflow | Self-attention (s) | Sampler (s) | VAE (s) |
|---|---:|---:|---:|
| WAN 5B FP8 | 2.542 → 2.447 | 11.090 → 10.800 | 27.570 → 26.666 |
| WAN 5B INT8 | 3.036 → 2.964 | 9.118 → 8.932 | 28.773 → 34.355 |
| WAN A14B Q4_K_S | 46.462 → 41.144 | 171.815 → 157.768 | 9.963 → 9.701 |

All jobs used 576 × 384 and four steps. Each 5B video had 97 frames at 24 fps. A14B produced 65 frames at 16 fps with two noise stages and a LightX2V LoRA on each. A14B self-attention saved **5.318 s** (11.45%). Encoder reuse and weight transfers contributed to the larger 61.229 s full-job difference. The second steps of both stages together took 60.934 → 58.756 s. On 5B, VAE variability exceeded the small attention gain.

All 259 frames matched before H.264 encoding and after RGB decoding. All 12 DiT hashes and three final latents matched. We tested the standalone node end to end on 5B FP8. The INT8 and A14B comparisons used the same kernel in the lab harness. The WAN node remains opt-in.

![Time spent in self-attention across the three video workflows](../charts/wan-attention.png)

[WAN test conditions, timings and limits](../evidence/wan22-attention-sm75-20261221.md)

### Comparison with Turing Utils

We tested our direct W4A4 checkpoints with the full Krea2-SM75 extension, native execution and the W8A8, Sage and SDPA attention backends from Turing Utils. For Moody v4 at 896 × 1152, the three-seed warm median fell from 16.447 to 13.889 s with our extension, a 15.55% time reduction. All 15 matched images across the Krea2-SM75 comparisons retained the native RGB. Turing Utils' W8A8 and Sage variants were faster in some workloads and changed the output images in the reported comparisons. The full 61-job experiment includes matched short and long prompts and 1–3 MP results. [Comparison and evidence](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/comparison.md).

### Linux cloud validation

We then reproduced the optimizations on two independent Tesla T4 workers in Colab and Kaggle. With official Krea 2 Turbo and the same graph, the published scaled FP8 weights took 56.0415 s after warm-up in Colab. Our direct BF16 → W4A4 conversion took 27.8831 s through the native backend. Our additional CUDA extension brought the same W4A4 file to 21.7015 s, saving 22.17% against native execution of those weights and 61.28% against the original published FP8 series. Conversion with native execution accounts for 82% of the measured time savings in that series. On Kaggle the repeated W4A4 pair was 25.9548 → 22.6826 s.

The original exact Turbo18plus v4 W4A4 and INT8 files were verified byte for byte on both T4 workers and the L4. The exact v4 W4A4 extension saved 15.92–21.56% of execution time across 1–3 MP in Colab and 16.05–21.79% in Kaggle. Across the two Krea 2 series and the supplementary exact-encoder comparison, all 44 paired T4 RGB outputs matched. The comparison with the byte-identical laptop pipeline produced different RGB hashes across devices in both runtime modes. The difference was identical between native and accelerated execution.

![Exact Turbo v4 W4A4 on the workstation, T4 and L4](../charts/cloud-turbo-v4-hardware.png)

L4 evaluated image generation with native Ada operators and our converted weights. The exact v4 W4A4 achieved 9.879 s at 896 × 1152, 23.493 s at 1248 × 1600 and 39.326 s at 1536 × 1952. Exact v4 INT8 achieved 13.441 s at 1 MP. At 1 MP, the official Turbo source executed in native BF16 at 20.374 s and the published scaled FP8 at 16.804 s, and our W4A4 conversion executed at 9.805 s. The separate SM75 extension is specific to compute capability 7.5.

WAN was evaluated on T4 with a single temporal VAE block for each clip. A14B warm job time went from 228.972 to 207.039 s in Colab and from 224.807 to 200.095 s in Kaggle. Decoded H.264 RGB varied. In four additional paired traces with seed 22001, every one of the 16 DiT steps, four latents and 356 float VAE frames matched. The traces isolate the decoded differences to the part of the graph after VAE. We retained the separate timing results and raw equality measurements.

The public sources gained portable Linux builds for the Krea 2 and WAN SM75 extensions. A compilation and library load check passed for all seven shared libraries in the two source distributions. [Full cloud report, timings, hashes and graphs](../evidence/cloud-validation-20261221.md).

## What carries over

For a compatible model, start with the least lossy source available and check the actual tensors. Measure first and warm jobs separately. When tuning CUDA, keep the same weights and compare decoded pixels as well as elapsed time. The [tools](reproduce.md) let you repeat those checks on your own models.

The initial experiments used one physical GPU. The later cloud validation adds independent T4 workers and L4 image measurements. Driver configuration, text encoding, temperature, cache state and resolution varied across series. Larger resolutions and several video cases have one matched pair per configuration. The [evidence catalogue](../evidence/README.md) records each comparison's conditions, including unsuccessful experiments. Source checkpoints, LoRAs, activation captures and generated images remain outside the lab repository.
