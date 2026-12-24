# SM75 Quant Lab

**English** · [Русский](README.ru.md)

**Methodology, conversion tools, CUDA kernels, and reproducible benchmarks for accelerating Krea 2 (and exploring SDXL / WAN 2.2) on 8 GiB NVIDIA Turing (SM75).**

On a **GeForce RTX 2070 Super Mobile (8 GiB VRAM, SM75)** at **896 × 1152, 8 steps**, our methodology brought warm Krea 2 Turbo v4 generation from **43.67 s** (`FP16*` source, pre-unlock) down to **16.66 s** via direct W4A4 ConvRot conversion and native execution (`−61.9%`), and down to **13.946–13.975 s** with exact SM75 CUDA kernels (Moody v4 matched series: **16.447 → 13.889 s**, `−15.55%`, 3/3 exact RGB). The same pipeline reproduced on **Tesla T4** (Colab: **56.04 → 27.88 → 21.70 s**, `−61.28%`, `2.58×` throughput) with **44/44 paired RGB matches** for the kernel step.

[Methodology](#acceleration-methodology) · [What worked vs what didn't](#what-worked-vs-what-didnt) · [Validation protocol](#validation-protocol) · [Tools](#tools) · [Quick start](#quick-start) · [Benchmarks](#benchmark-summary) · [Full history](docs/history.md) · [Reproduction guide](docs/reproduce.md) · [GUI/CLI Converter](https://github.com/Lotargo/sm75-quant-studio) · [Runtime extension](https://github.com/Lotargo/ComfyUI-Krea2-SM75)

## Acceleration methodology

The biggest gain came from **eliminating runtime dequantization and moving to native low-precision ConvRot operators** supplied by `comfy-kitchen`. Exact SM75 CUDA kernels then cut another **15–22%** off the remaining execution time without altering a single RGB pixel.

```text
Original checkpoint (BF16 / F32 / scaled FP8)
  │
  ▼  1. Inspect actual source precision (avoid redundant requantization)
  │     quantize.py (--architecture krea2 --format w4a4 | int8 [--scaled-fp8])
  │     repack_q8cr.py (lossless Q8_CR GGUF -> native safetensors)
  │     convert_encoder.py (Qwen3-VL-4B scaled FP8 -> INT8 ConvRot)
  ▼  2. Run native ConvRot execution (biggest speedup: 82% of total saving on Colab T4)
  │     Standard ComfyUI loader + comfy-kitchen ConvRot GEMM
  │
  ▼  3. Add exact SM75 CUDA specialization (zero pixel drift on fixed weights)
  │     build_cuda.py -> ComfyUI-Krea2-SM75 / ComfyUI-WAN-SM75
  │     Grouped FP16 attention, fused Q/K RMSNorm + RoPE + gate, fused block ops
  ▼  4. Verify at all four levels before trusting a timing number
        Weight L2 error -> MLP output error -> Visual check -> Bitwise RGB / DiT SHA-256
```

### Step 1: Switch from dequantizing formats to native ConvRot

Smaller files do not automatically run faster on SM75. Standard GGUF quantizations (`Q8_0`, `Q2_K`) and unscaled FP8 fall back to manual casting/dequantization per layer (`manual cast: torch.float16`), running nearly as slow as FP16. Native `INT8` and `W4A4` ConvRot execute directly through `comfy-kitchen`'s integer kernels.

On **Colab T4** (official Krea 2 Turbo, 896 × 1152, 8 steps):

| Stage | Warm median (s) | Step saving | Share of total saving |
|---|---:|---:|---:|
| Published FP8 scaled | 56.042 | Baseline | - |
| + Direct BF16 → W4A4 ConvRot (native execution) | 27.883 | −28.158 s | **82%** |
| + Exact SM75 CUDA kernels (same W4A4 weights) | **21.702** | −6.182 s | **18%** |
| **Total** | **21.702** | **−34.340 s (−61.28%)** | **100%** |

### Step 2: Quantize directly from the cleanest available source

Avoid chaining quantizations (`BF16 → FP8 → INT8 → W4A4`). On Moody v4 (256 linear matrices):

- **Direct BF16 → INT8** cut sampled relative L2 weight error from **3.7475%** (earlier FP8-derived route) to **0.8998%**, improving **all 256/256 matrices**. [Data](evidence/moody-int8-source-errors.json)
- **Direct BF16 → W4A4** cut relative L2 weight error from **17.088%** (via INT8) to **16.541%** and median first-MLP output error from **4.913%** to **4.683%** across 8 recorded inputs, again improving **all 256/256 matrices** with unchanged warm speed (~17.34 s). [Source study](docs/history.md#source-precision)
- Always check real stored precision instead of trusting a filename: in our Turbo v4 `F32` source, all 12,155,092,992 FP32 values survived an FP16 round-trip exactly, and all 664,980,044 FP8 values matched.

![Moody v4 reconstruction and MLP errors](charts/source-precision.png)

### Step 3: Pick weight + activation precision deliberately

Keeping the exact same **7.54 GB** packed 4-bit weights and scales constant on Turbo v4 (post-unlock, 896 × 1152, 8 steps):

| Format | File (GB) | Warm median (s) | First run (s) | MLP relative RMSE vs FP16 |
|---|---:|---:|---:|---:|
| FP16 | 24.98 | 33.102 | 48.313 | 0% |
| INT8 ConvRot | 13.79 | 23.712 | 32.603 | 0.246% |
| W4A16 (expand to FP16) | 7.54 | 31.00 | 36.01 | 2.65% (separate test) |
| W4A8 (expand to INT8) | 7.54 | 24.575 | 29.783 | 2.655% |
| **W4A4 (native INT4)** | **7.54** | **16.213** | **24.379** | **4.426%** |

Use **W4A4** for maximum speed and smallest footprint, and **INT8** when closeness to FP16 matters more. Relative to **INT8**, W4A4 cuts warm time by **1.44×–1.71×** (`−30.6%` on RTX 2070 Super pre-unlock `24.00 → 16.66 s`, `−33.5%` on Colab T4 native `41.91 → 27.88 s`, `−41.6%` on Colab T4 with SM75 kernels `37.14 → 21.70 s`). Relative to **FP16 / FP8**, W4A4 reaches **2.01×–2.62×**.

Repacking an existing `Q8_CR` GGUF into native safetensors (`repack_q8cr.py`) keeps the exact INT8 payload while avoiding recurring GGUF preparation pauses in interactive sessions.

#### Visual format comparisons

Generated comparison images stay in the companion [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75/tree/main/benchmarks/images) repository so this lab stays code- and data-only. Composition sensitivity varies by scene:

- **Close-up portraits (`seed 26000 / 26001`):** **F32 / INT8 / W4A4** preserve nearly the same face, pose, scarf, and framing, with softer skin/freckle texture and minor background shifts under W4A4.
- **Wide scenes (`seed 27001`):** **BF16**, **FP8 scaled**, and **INT8 ConvRot** preserve nearly identical composition, while **W4A4 ConvRot** can shift locomotive/building geometry and camera angle while keeping a coherent scene. *(By contrast, SM75 CUDA kernels on fixed weights preserve exact RGB in all cases.)*

> **Practical guideline:** in our tested scenes, W4A4 works well for fast portrait iteration and non-architectural subjects where exact rigid geometry is not critical; when strict architecture, perspective, or fine object details matter, INT8 is the safer choice. Always compare both on your own seeds. The methodology (native ConvRot + direct conversion + exact SM75 kernels) is general across architectures, whereas applicability to new model families still requires dedicated layer checks and potentially different kernels.

![Moody Krea 2 v4 portrait comparison, seed 26001: INT8 ConvRot, W4A4 via FP8/INT8, and W4A4 direct from BF16](https://raw.githubusercontent.com/Lotargo/ComfyUI-Krea2-SM75/main/benchmarks/images/portrait-moody-v4-seed26001.png)

![Krea 2 Turbo 18plus v4 portrait comparison, seed 26000: F32 source, INT8 ConvRot, and W4A4 ConvRot](https://raw.githubusercontent.com/Lotargo/ComfyUI-Krea2-SM75/main/benchmarks/images/portrait-turbo-v4-seed26000.png)

![Official Krea 2 Turbo on Colab T4, seed 27001: BF16, FP8 scaled, INT8 ConvRot and W4A4 ConvRot](https://raw.githubusercontent.com/Lotargo/ComfyUI-Krea2-SM75/main/benchmarks/images/cloud-krea2-quality-seed27001.png)

![Exact Turbo v4 checkpoints on Colab T4, seed 26011: INT8 ConvRot vs W4A4 ConvRot](https://raw.githubusercontent.com/Lotargo/ComfyUI-Krea2-SM75/main/benchmarks/images/cloud-turbo-v4-quality-seed26011.png)

More visual checks: [Official Turbo on L4 (native Ada)](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/cloud-l4-krea2-quality-seed27001.png) · [Exact v4 on L4](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/cloud-l4-turbo-v4-quality-seed26011.png) · [Same pipeline on RTX 2070 Super vs Kaggle T4](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/images/local-kaggle-exact-pipeline.png) (shows cross-device drift; within each T4 worker the extension preserves exact RGB).

### Step 4: Specialize exact CUDA kernels for SM75

With weights fixed, the remaining runtime goes to attention and elementwise block overhead. Our CUDA libraries (`cuda/`) preserve PyTorch's reduction order and intermediate FP16 rounding:

- **Grouped FP16 attention (`grouped.cu`)**: Krea 2 shares 12 K/V heads across 48 query heads. Direct grouped indexing in 128 × 128 tiles eliminates physical K/V replication.
- **Fused attention edge ops (`edge.cu`)**: fused Q/K RMSNorm + RoPE (only the rounding-faithful variant was kept) and fused sigmoid attention gating.
- **Fused block ops (`blocks.cu`)**: guarded FP16 single-stream block RMSNorm, modulation, and gated residual operations.
- **WAN 2.2 self-attention (`wan.cu`)**: opt-in `128 × 128` tile self-attention for verified 5B and A14B shapes.

Every new eligible tensor shape is verified against PyTorch once at runtime; mismatches or unsupported shapes automatically fall back to stock PyTorch.

## What worked vs what didn't

| Experiment | Outcome | Evidence |
|---|---|---|
| Native INT8 / W4A4 ConvRot (`comfy-kitchen`) | **Kept** - biggest speedup (−45.0% / −61.9% pre-unlock Turbo v4) | [Pre-unlock report](evidence/krea2-pre-unlock-20261220-report.md) |
| Direct BF16 → W4A4 / INT8 conversion | **Kept** - improved all 256/256 matrices at identical runtime | [Source precision](docs/history.md#source-precision) |
| Lossless `Q8_CR` GGUF → safetensors repack | **Kept** - identical INT8 payload, steadier native reuse | [History](docs/history.md#keeping-the-same-int8-weights-in-safetensors) |
| Exact SM75 attention & block kernels | **Kept** - −15.55% Moody (local), −22.17% Turbo (Colab T4), exact RGB | [Turing comparison](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/comparison.md) |
| Qwen3-VL-4B scaled FP8 → INT8 encoder | **Kept** - 252 language matrices quantized, 315 vision tensors untouched | [Encoder data](evidence/encoder.json) |
| FP16 VAE on SDXL (Juggernaut XL) | **Kept for SDXL** - −38.6% at 1024² (Krea already used FP16 VAE) | [SDXL report](evidence/juggernaut-xl-quant-20261220-report.md) |
| `Q8_0` / `Q2_K` GGUF | **Rejected** - ~45 s vs 47.55 s FP16 due to dequant overhead | [GGUF data](evidence/gguf-benchmark.json) |
| `Q4_CR_L` GGUF (W4A8 path) | **Rejected** - >600 s warm-up despite byte-verified payload (unexplained) | [Q4 check](evidence/q4-verification.json) |
| Driver unlock (`nv-uefi-unlocker` + GSP) | **Optional** - +40.6% FP16 GEMM, −24.2% FP16 render, only −1.2%/−2.7% on INT8/W4A4 | [Paired report](evidence/krea2-post-unlock-20261220-paired-report.md) |
| TensorRT SwiGLU MLP | **Rejected** - faster single MLP (40.49 → 38.52 ms), slower full job (24.00 → 25.79 s) | [TRT data](evidence/tensorrt-renders.json) |
| Compact resident buffer arena | **Rejected** - −6.2% PyTorch active memory, no end-to-end speedup (16.05 → 16.50 s) | [Arena report](evidence/krea2-resident-arena-sm75-20261220-report.md) |
| Weight caching / extra CUDA streams | **Rejected** - −68% PCIe upload traffic, saved only 0.069 s (copies overlapped compute) | [Residency report](evidence/krea2-weight-residency-20261220-report.md) |
| Faster non-exact rotation kernel | **Rejected** (exact path) - 16.76 → 15.72 s, changed all 5/5 RGB pairs | [Fusion report](evidence/krea2-w4a4-fused-20261220-report.md) |
| Direct BF16/FP32 Qwen3-VL → INT8, 6-VAE test, approximate fast stack & baked 4-step W4A4 | **Kept (separate from bit-exact ref)** - +13.41 dB 6-blk encoder PSNR, 11.31 s 8-step / 7.90 s 4-step baked (1 MP) | [Fast SM75 report](evidence/krea2-fast-sm75-20261224.md) |

## Validation protocol

We separate **weight quantization changes** from **execution/kernel changes** using four checks:

1. **Weight reconstruction error** (relative L2 against original BF16/F32 tensors across all 256 matrices).
2. **Layer output error** (relative RMSE / median error on recorded real MLP activations).
3. **Visual comparison** (side-by-side renders on matched seeds and prompts).
4. **Exact hash equality** (decoded RGB SHA-256, intermediate DiT hashes, and pre-encoding float VAE frames for video).

**Rule:** changing CUDA execution with fixed weights must preserve **exact RGB / tensor hashes**. Changing weight precision is measured with levels 1–3 and never presented as lossless.

## Tools

| Tool | Purpose & scope |
|---|---|
| [quantize.py](tools/quantize.py) | Convert Krea 2 (checked 256-matrix layout, BF16/FP16/F32/unscaled FP8, or `--scaled-fp8` for 224 scaled matrices in 430 tensors; optional `--bake-lora` / `--lora-strength` streaming FP32 LoRA merge) to native W4A4/INT8 ConvRot, and WAN 5B (306 matrices) to INT8. *Does not include the SDXL lab prototype.* |
| [repack_q8cr.py](tools/repack_q8cr.py) | Losslessly move compatible `Q8_CR` GGUF tensors into native safetensors with `comfy_quant` metadata (requires `gguf`). |
| [convert_encoder.py](tools/convert_encoder.py) | Convert Qwen3-VL-4B (`qwen3vl_4b_fp8_scaled`, BF16, or FP32 with optional `--keep-f32-embed`) to INT8 ConvRot (252 language matrices), keeping vision weights untouched (or BF16 with `--keep-f32-embed`). Explicitly blocks W4A4 on Qwen3-VL. |
| [build_cuda.py](tools/build_cuda.py) | Compile the four SM75 CUDA libraries (`grouped`, `edge`, `blocks`, `wan`) for Windows or Linux using pinned CUTLASS and PyTorch headers. |
| [CUDA source](cuda/) | `grouped.cu`, `edge.cu`, `blocks.cu` (Krea 2) and `wan.cu` (WAN 2.2 self-attention). |
| [ComfyUI nodes](nodes/) | `ComfyUI-Krea2-SM75` (automatic startup patch, `NODE_CLASS_MAPPINGS = {}`) and `ComfyUI-WAN-SM75` (opt-in `WanExactSM75` node). |
| [benchmark.py](tools/benchmark.py) | Capture matched ComfyUI API runs and compare execution times, graph digests, and decoded RGB hashes (video requires FFmpeg/FFprobe). |
| [cloud_bench.py](tools/cloud_bench.py) | Replay the official Krea 2 cloud series from pinned public sources on a single Linux GPU. |
| [wan_tensor_trace.py](tools/wan_tensor_trace.py) | Instrumentation node to hash WAN DiT steps, latents, and pre-encoding float VAE frames. |
| [plot_results.py](tools/plot_results.py) | Rebuild the local bilingual PNG/SVG charts from JSON evidence. |
| [plot_cloud.py](tools/plot_cloud.py) | Rebuild the four bilingual cloud benchmark charts from JSON evidence. |
| [export_evidence.py](tools/export_evidence.py) | Maintainer utility for refreshing compact JSON files from raw lab run directories. |

**Scope limits:** `quantize.py` intentionally validates exact checked layer counts (`krea2`: 256 matrices, `wan`: 306 matrices) and rejects mixed checkpoints or unknown quantized schemas. `convert_encoder.py` targets the checked `qwen3vl_4b_fp8_scaled` layout. The SDXL Juggernaut XL converter remains an unpublished prototype.

### How the converter works (`quantize.py`)

- **Source loading & validation:** accepts pure diffusion safetensors in `BF16`, `FP16`, `F32`, or unscaled `F8_E4M3`/`F8_E5M2`. With `--scaled-fp8`, validates the checked Krea 2 E4M3FN layout (224 scalar-scaled matrices within 430 diffusion tensors, `comfy_quant` JSON records, positive finite FP32 scales) and restores weights in FP32 before rotation. Mixed full checkpoints and unknown schemas are rejected.
- **Layer selection:** for `krea2`, quantizes only the 256 linear matrices matching `KREA_LINEAR` (`attn.{gate,wk,wo,wq,wv}` and `mlp.{down,gate,up}` in `blocks.*` and `txtfusion.*`); for `wan`, selects 306 2D `.weight` matrices. All non-selected floating-point tensors are written unchanged in `FP32`.
- **FP32 math + ConvRot packing:** casts each selected weight to `FP32` (`.float()`), verifies finiteness, and applies Walsh-Hadamard rotation before quantization:
  - `INT8`: normalized Hadamard rotation via `comfy_kitchen.tensor.int8_utils` (`convrot_groupsize` = `256`, `64`, `16`, or `4`), then symmetric per-output-channel scaling (`scale = amax / 127`, `round().clamp(-128, 127)`).
  - `W4A4`: `comfy_kitchen.quantize_convrot_w4a4_weight(..., convrot_groupsize=256, stochastic_rounding=0)` (requires column count divisible by 256).
- **Safe safetensors output:** emits native `comfy_quant` metadata and `_scale` tensors into a `.safetensors.partial` file, calls `fsync`, re-reads the entire staged file to verify header equality, tensor shapes/dtypes, and full-payload SHA-256, then atomically renames to the target path. Existing outputs are never overwritten.

The companion tools handle the rest of the pipeline: `repack_q8cr.py` copies compatible `Q8_CR` GGUF tensors into native safetensors without requantizing, and `convert_encoder.py` converts the 252 language matrices of `qwen3vl_4b_fp8_scaled` to INT8 while leaving all 315 vision tensors untouched.

## Quick start

Tested environment: Windows 11 and Linux cloud workers, **ComfyUI 0.47.3** (`e99239b`), **PyTorch 2.13.0+cu130**, **comfy-kitchen 0.2.42**, **CUDA Toolkit 13.0** (MSVC 14.43 on Windows). Run inside your ComfyUI Python environment and write each output to a new file:

```powershell
# 1. Convert diffusion weights (choose one route)
python tools/quantize.py input-bf16.safetensors output-w4a4.safetensors --architecture krea2 --format w4a4 --device cuda
python tools/quantize.py input-bf16.safetensors output-int8.safetensors --architecture krea2 --format int8 --device cuda
python tools/quantize.py input-scaled-fp8.safetensors output-scaled-w4a4.safetensors --architecture krea2 --format w4a4 --scaled-fp8
python tools/repack_q8cr.py input-Q8_CR.gguf repacked-int8.safetensors

# 2. Convert the text encoder (optional, tested layout)
python tools/convert_encoder.py qwen3vl_4b_fp8_scaled.safetensors qwen3vl_4b-INT8-ConvRot.safetensors

# 3. Build the SM75 CUDA libraries
git clone https://github.com/NVIDIA/cutlass.git cutlass
git -C cutlass checkout da5e086dab31d63815acafdac9a9c5893b1c69e2
python tools/build_cuda.py --cutlass cutlass
```

See the [reproduction guide](docs/reproduce.md) for node installation, A/B benchmarking with `benchmark.py`, cloud reproduction, regression checks (`tests/`), and figure generation. No checkpoints, LoRAs, activation captures, or generated images are stored in this repository.

## Benchmark summary

### Krea 2 at 896 × 1152, 8 steps (warm full-job medians)

| GPU · model and series | Original checkpoint (s) | Our INT8 ConvRot, native → SM75 (s) | Our W4A4 ConvRot, native → SM75 (s) |
|---|---:|---:|---:|
| RTX 2070 Super · Moody v4 archive (settings unavailable) | 49.425 (12 jobs) | n/a | n/a |
| RTX 2070 Super · Turbo v4, pre-unlock | 43.67 (`FP16*`) | 24.00 | **16.66** |
| RTX 2070 Super · Turbo v4, post-unlock (GSP) | 33.10 (`FP16*`) | 23.71 | 16.21 |
| RTX 2070 Super · Turbo v4, short-prompt matched series | n/a | n/a | 16.257 → **13.946** |
| RTX 2070 Super · Moody v4, full-extension matched series | n/a | n/a | 16.447 → **13.889** |
| Colab T4 · official Turbo | 56.04 (FP8 scaled)<br>56.22 (BF16 as FP16) | 41.91 → 37.14 | 27.88 → **21.70** |
| Kaggle T4 · official Turbo, initial series | 54.99 (FP8 scaled)<br>54.53 (BF16 as FP16) | 41.01 | 27.08 |
| Kaggle T4 · official Turbo, corrected loader rerun | n/a | 42.08 → 37.45 | 25.95 → **22.68** |
| Colab L4 · official Turbo (native Ada) | 16.80 (FP8 scaled)<br>20.37 (native BF16) | 13.43 | **9.80** |

*Arrows denote paired kernel comparisons on identical converted weights; single values denote native execution.* The earlier Turbo v4 exact-attention series (prior norm/residual kernels already active on both sides) measured **15.249 → 13.975 s** (`−8.4%`) at 1 MP, **39.107 → 35.100 s** (`−10.2%`) at 2 MP, and **72.840 → 64.165 s** (`−11.9%`) at 3 MP with 6/6 exact RGB pairs and 48 matching DiT hashes.

### Cloud scaling on exact Turbo v4 W4A4

| Resolution | RTX 2070 Super, attn control → SM75 (s) | Colab T4 native → SM75 (s) | Kaggle T4 native → SM75 (s) | L4 native Ada (s) |
|---|---:|---:|---:|---:|
| 896 × 1152 | 15.249 → 13.975 | 25.806 → 21.697 | 25.890 → 21.736 | **9.879** |
| 1248 × 1600 | 39.107 → 35.100 | 67.102 → 55.316 | 66.698 → 54.296 | **23.493** |
| 1536 × 1952 | 72.840 → 64.165 | 123.787 → 97.101 | 121.816 → 95.267 | **39.326** |

Across official Turbo, exact v4, and the exact laptop-encoder trial, **44/44 paired T4 images matched stock RGB** on fixed weights. [Cloud report](evidence/cloud-validation-20261221.md) · [Cloud charts](charts/README.md)

![Our converted Turbo v4 W4A4 on RTX 2070 Super, T4 and L4](charts/cloud-turbo-v4-hardware.png)

### First run vs warm runs & driver unlock (Turbo v4, pre-unlock)

| Representation | File (GB) | First run (s) | Warm median (4 runs, s) | Post-unlock warm (s) |
|---|---:|---:|---:|---:|
| FP16* | 24.98 | 61.23 | 43.67 | 33.10 (−24.2%) |
| INT8 ConvRot | 13.79 | 36.05 | 24.00 | 23.71 (−1.2%) |
| **W4A4 ConvRot** | **7.54** | **24.14** | **16.66** | **16.21 (−2.7%)** |

Both ConvRot formats **before** the driver unlock beat FP16 **after** it. All 15 same-format before/after RGB pairs matched. The tools do not require a driver modification. [Pre-unlock](evidence/krea2-pre-unlock-20261220-report.md) · [Paired unlock](evidence/krea2-post-unlock-20261220-paired-report.md)

![Krea 2 Turbo v4 first and warm generations](charts/cold-warm.png)

### SDXL (Juggernaut XL Ragnarok, 18 steps, DPM++ 2M / Karras, CFG 5)

Switching VAE from FP32 to FP16 on the original FP16 checkpoint at 1024 × 1024 cut warm job time from **17.29 to 10.62 s** (`−38.6%`, median RGB MAE `0.126/255`). Holding VAE at FP16:

| UNet format | 1024 × 1024 (4 warm runs) | 1536 × 1952 (1 matched seed) |
|---|---:|---:|
| FP16 | **10.41 s** | 196.77 s |
| INT8 ConvRot | 11.25 s | 121.87 s |
| W4A4 ConvRot | 10.62 s | **113.00 s** |

At 3 MP the UNet spilled to system memory on every pass, so W4A4 saved **83.77 s (−42.6%)** with visible composition changes. [SDXL report](evidence/juggernaut-xl-quant-20261220-report.md)

![Juggernaut XL at 18 steps](charts/sdxl-juggernaut.png)

### WAN 2.2 video

On [WAN 2.2 A14B](evidence/wan22-attention-sm75-20261221.md), self-attention fell from **46.46 to 41.14 s** (`−5.318 s`) locally; on 5B INT8 it saved 0.072 s while total time shifted from 40.331 to 45.905 s alongside a longer VAE decode. All 3 local pairs matched 259 frames, 12 DiT hashes, and 3 latents. On T4, A14B warm full-job time fell **228.972 → 207.039 s** (Colab) and **224.807 → 200.095 s** (Kaggle); 4 instrumented pairs matched all **16 DiT steps, 4 latents, and 356 float VAE frames** before H.264 encoding (decoded H.264 hashes differed). [Cloud WAN validation](evidence/cloud-validation-20261221.md#wan-22-colab-t4)

![WAN 2.2 cloud warm timings](charts/cloud-wan-kernels.png)

---

[Full report](docs/history.md) · [Research summary](docs/summary.md) · [Reproduction guide](docs/reproduce.md) · [Evidence catalogue](evidence/README.md) · [Charts](charts/README.md) · [Apache-2.0](LICENSE) · [Attribution](NOTICE.md)
