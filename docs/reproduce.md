# Reproduction guide

**English** · [Русский](reproduce.ru.md) · [Home](../README.md) · [Full report](history.md)

## Environment

The CUDA builds target SM75 on Windows x64 and Linux x86_64. The recorded environment uses PyTorch 2.13.0+cu130, CUDA Toolkit 13.0, comfy-kitchen 0.2.42 and ComfyUI 0.47.3 at revision `e99239b`. On Windows use Visual Studio 2022 MSVC 14.43. On Linux use the CUDA Toolkit and a compatible C++ compiler. Use the Python executable from that ComfyUI installation. The existing installation supplies PyTorch, comfy-kitchen, safetensors and aiohttp. The Q8_CR repacker additionally uses `gguf`, the plots require `matplotlib` and `numpy`, and video comparison requires FFmpeg and FFprobe on PATH.

```powershell
python -m pip install gguf matplotlib numpy pillow aiohttp safetensors
```

Install any missing packages in your environment with versions compatible with the host. The standalone conversion and build scripts expect these dependencies to be installed. The [driver unlock](../evidence/krea2-post-unlock-20261220-paired-report.md) was a separate experiment. You can run these tools with the original driver configuration.

## Quantizing original weights

Choose a pure diffusion-model safetensors file with BF16/FP16/FP32 weights or unscaled FP8 tensors. Krea 2's checked architecture has 256 quantizable linear matrices. The checked WAN 5B has 306. The converter reads each tensor, calculates the ConvRot scales and packed codes in FP32, copies other floating-point tensors to FP32 and writes a staged native state dict. It verifies the complete payload and tensor shapes before renaming the output. Mixed full checkpoints are rejected.

For the checked scaled E4M3FN Krea 2 layout, pass `--scaled-fp8`. The converter validates the layout of 224 scaled matrices within the 430 diffusion tensors, checks their scalar FP32 scales and `comfy_quant` records, and restores them in FP32 before ConvRot. The complete BackTo2K W4A4 conversion reproduced the installed tensor payload exactly. Other quantized schemas are rejected. The separate encoder script supports the checked scaled Qwen3-VL encoder. [Verification](../evidence/backto2k-converter-verification.json)

```powershell
python tools/quantize.py krea-original.safetensors krea-w4a4.safetensors --architecture krea2 --format w4a4
python tools/quantize.py krea-original.safetensors krea-int8.safetensors --architecture krea2 --format int8
python tools/quantize.py krea-scaled.safetensors krea-scaled-w4a4.safetensors --architecture krea2 --format w4a4 --scaled-fp8
python tools/quantize.py wan-original.safetensors wan-int8.safetensors --architecture wan --format int8 --device cpu
python tools/convert_encoder.py qwen3vl_4b_fp8_scaled.safetensors qwen3vl_4b-int8.safetensors
```

Keep your original file. Put the new diffusion model into ComfyUI's diffusion_models directory and select it through the ordinary UNETLoader with default weight dtype. Put the encoder into text_encoders and select it through CLIPLoader. Both produce the metadata consumed by the installed native loader. The current direct CLI deliberately checks the layer counts from the experiments. Extend the selector only after checking the new model schema and kernels. Krea 2 W4A4 and the established INT8 paths were evaluated in full graphics workflows in the lab. The portable conversion scripts were checked with synthetic weights and real metadata shapes. They do not distribute any model.

To migrate a native Q8_CR GGUF made by compatible ComfyUI-GGUF, use the following command. The repacker validates Q8_CR metadata, copies the quantized payload and reopens the finished safetensors.

```powershell
python tools/repack_q8cr.py source-Q8_CR.gguf native-int8.safetensors
```

The earlier lab used ComfyUI-GGUF's own converter as a dependency. Its verified invocation included `--src`, `--dst`, `--quant-type Q8_CR`, `--streamed`, and `--quantization-device cpu` or `auto`. Obtain that converter separately and check its version/options. Standard GGUF Q8_0 and Q4_K_S are different representations and the repacker requires the native Q8_CR metadata.

## Build and install the CUDA extensions

On Windows, use an x64 Developer PowerShell or Command Prompt with MSVC 14.43 and CUDA Toolkit 13.0 available. On Linux, run the same commands in the ComfyUI Python environment with `nvcc` on PATH. Obtain the exact CUTLASS revision used by the experiment.

```powershell
git clone https://github.com/NVIDIA/cutlass.git
git -C cutlass checkout da5e086dab31d63815acafdac9a9c5893b1c69e2
python tools/build_cuda.py --cutlass cutlass
```

The script compiles four SM75 libraries into the corresponding node folders using PyTorch's installed CUDA Attention headers and the external CUTLASS headers. Linux uses the installed PyTorch C++ ABI and shared-library search path.

- `nodes/ComfyUI-Krea2-SM75` contains the Krea extension. Copy the entire folder with `grouped.dll`, `edge.dll` and `blocks.dll` on Windows, or `libgrouped_sm75.so`, `libedge_sm75.so` and `libblocks_sm75.so` on Linux, to `ComfyUI/custom_nodes` and restart. It automatically specializes eligible Krea 2 FP16 attention and block operations, verifies new shapes against PyTorch, supports the checked shared FP16 reference bias, and falls back on a failed equality check. The runtime verifies software versions and source-file fingerprints. If the installed code changes, the extension logs that it skipped initialization. Set `KREA2_SM75_BLOCKS_DISABLE=1` to compare attention alone. A file named `DISABLED` in the extension directory or `KREA2_SM75_DISABLE=1` disables both sets of kernels on restart.
- `nodes/ComfyUI-WAN-SM75` contains a separate opt-in WanExactSM75 node. Copy the folder with `wan.dll` on Windows or `libwan_sm75.so` on Linux into `custom_nodes`. In the workflow, connect the node to MODEL after loading weights, LoRA and ModelSamplingSD3. Connect its output to the sampler. For the two-stage A14B workflow use one instance for each MODEL branch. The currently verified tensor shapes are 5400 tokens with 24 heads and 14688 tokens with 40 heads. The separate node completed full video generation on T4 with FP8, INT8 and A14B. Other graph inputs fall through to stock computation.

Build outputs are intentionally local and excluded from Git. The public source rebuild produced machine instructions identical to the earlier measured DLLs on the recorded workstation. The new platform build scripts compiled and loaded all seven shared libraries across the lab and standalone source distributions on Linux. That compile/load check targeted SM75 from an Ada worker. Actual SM75 execution was verified on T4 with the equivalent Linux ABI adaptation. [Build evidence](../evidence/cloud/linux-portability-verification.json).

## Reproduce an A/B comparison using ComfyUI

Export the workflow as API-format JSON with `KSampler` or `KSamplerAdvanced` and `SaveImage` or `SaveVideo`. The client sets the same seed on every sampler in a job. By default it runs seeds 26000–26004. Preserve prompts, dimensions, scheduler, sampler, steps and seed sequence. Use a fresh server process for the cold-run series, allow it to warm once, and use distinct seeds for the subsequent jobs. Record the baseline with the Krea extension disabled. Restart in the candidate mode and repeat the same graph. For WAN, prepare two equivalent graphs with the node only in the candidate. Keep both graphs for review. Replace the example paths with your own.

```powershell
python tools/benchmark.py capture --url http://127.0.0.1:8188 --graph graph-base.json --output-dir "C:/path/to/ComfyUI/output" --report baseline.json
# Start the candidate mode, then run the same seed series.
python tools/benchmark.py capture --url http://127.0.0.1:8188 --graph graph-candidate.json --output-dir "C:/path/to/ComfyUI/output" --report candidate.json
python tools/benchmark.py compare baseline.json candidate.json
```

The client records execution events, graph digest and decoded RGB hashes for SaveImage and SaveVideo. Compare the first seed separately and inspect the other matched pairs. Check `rgb_exact` for each pair and inspect any graph changes if `same_api_graph` is false. For video the tool requires ffmpeg/ffprobe.

## Reproduce the cloud series

The [historical cloud harness](../tools/cloud_bench.py) was used on Colab and Kaggle for the official Krea 2 Turbo source series. It pins ComfyUI, the lab converter, the earlier extension and model source revisions, installs PyTorch 2.13.0+cu130 and requirements in a Python environment on the worker, downloads public BF16/FP8/encoder/VAE files with SHA-256 verification, converts INT8 and W4A4, builds the guarded T4 extension and records matched jobs. It uses one visible GPU, requires Internet access, the CUDA Toolkit on T4 and roughly 100 GB of free local disk for the environment and checkpoints. Run it in a fresh Linux Colab or Kaggle runtime with an allocated GPU and `huggingface_hub` installed.

```bash
python tools/cloud_bench.py
```

The harness includes the measured Linux adaptation of the historical extension revision. The current build scripts support Linux directly. On L4 the harness uses native execution with the converted checkpoints. For the supplemental native BF16 series on L4, run the published BF16 graph with `--bf16-unet --fp16-vae --use-pytorch-cross-attention`. The [cloud evidence](../evidence/cloud/) contains per-worker graph JSON, source identities and captures. The exact Turbo18plus v4 trials use separately obtained checkpoints with the recorded SHA-256 values. Match the encoder and VAE identities when comparing outputs. At larger resolutions the report records one warm job per configuration.

### WAN raw output equality

The [WAN API graphs](../evidence/cloud/colab-t4-wan/) use temporal VAE tile size 128 for the 97-frame 5B output and 96 for the 65-frame A14B output. This avoids the previous multi-block temporal boundary issue. Use the same input image and seed for each paired graph. The [raw-tensor tracing node](../tools/wan_tensor_trace.py) is the instrumentation from the separate equality experiment used to locate H.264 RGB differences.

Copy `tools/wan_tensor_trace.py` to a temporary directory within `ComfyUI/custom_nodes` as `wan_tensor_trace/__init__.py`. Before each single-job server start, set `WAN_TRACE_LOG` to a fresh absolute JSONL path in an existing directory. Generate a stock job with seed 22001, restart with the optimized WAN graph and a different trace path, and repeat the seed. Compare corresponding DiT input/output hashes, the final latent hash and every float VAE frame hash in the two JSONL files. The tracing copies tensors to the CPU for hashing, so measure elapsed time separately with tracing disabled. The published [raw comparison](../evidence/cloud/kaggle-t4-wan-raw/raw-validation-summary.json) uses this method.

## Regression checks

The synthetic conversion smoke test builds tiny source models, converts each supported route, validates tensor payload and representative outputs through safetensors, and checks overwrite prevention. It runs in a temporary directory. Build the CUDA extensions before testing attention.

```powershell
python tests/conversion_smoke.py
python tests/wan_dispatch.py --comfy-root "C:/path/to/ComfyUI"
python tests/wan_sweep.py
python tools/plot_results.py
python tools/plot_cloud.py
```

The WAN dispatcher check deliberately supplies a broken synthetic result to verify fallback. The WAN sweep compares the six variants against PyTorch's SDPA using the verified tensor shapes. Keep enough free VRAM for the large synthetic test.

## Regenerate the figures

Run `python tools/plot_results.py` and `python tools/plot_cloud.py` from the repository root with Matplotlib and NumPy installed. These scripts use the published JSON files and require no GPU or checkpoints. They write the [English figures](../charts/README.md) and their [Russian counterparts](../charts/README.ru.md) as PNG and SVG.

The [catalogue](../evidence/README.md) links to the measurements. The [manifest](../evidence/manifest.json) records the original artifact hashes and paths or public identifiers. The reports have been edited and translated. Their file hashes differ from the original records. `tools/export_evidence.py` is a maintainer utility for refreshing numerical data from the original lab directory. It preserves the bilingual reports.
