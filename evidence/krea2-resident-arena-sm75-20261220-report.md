# Resident memory arena and FP16 attention for Krea 2 on SM75

**English** · [Русский](krea2-resident-arena-sm75-20261220-report.ru.md) · [All reports](README.md)

December 20, 2026 · RTX 2070 Super Mobile, 8 GiB · PyTorch 2.13.0+cu130, ComfyUI 0.47.3, comfy-kitchen 0.2.42, Dynamic VRAM, FP16 VAE.

All comparisons use the same W4A4 ConvRot quantized from F32, with identical prompt, size and seed, Euler / simple, 8 steps, CFG 1, INT8 encoder and batch 1. We compare decoded RGB pixels directly, without tolerances. The control graph uses our previously validated CUDA kernel port. We run each new variant in a separate laboratory process.

## Implementation

- Arena is a bounded FP16 region allocated once for sampling, with views for normalized activation and residual. Normalization and gated residual write their results into these views while preserving the previous rounding behavior. We release the buffer after sampling, including when an exception occurs. In compact mode the DiT inner loop owns the residual and updates it in place, leaving a single view for normalization.
- SM75 attention uses PyTorch's original FP16 memory-efficient attention, grouping four Q heads per K/V head with stride-0 views. This eliminates physical replication of K/V. We reconstruct the output in the original token and head order. Attention remains unquantized. For each new Q/K/V shape actually encountered, we perform a direct `torch.equal` check before ordinary generation.

From our earlier CUDA kernels and resident execution experiments, we reused the principles of memory-region ownership, views, reuse and explicit allocation accounting. ComfyUI handles matrix operations and weight storage. The experimental path is limited to a single FP16 Krea 2 graph without patches or hooks.

On synthetic inputs (4074, 7842 and 11754 tokens, 48 Q heads, 12 K/V heads, head dimension 128), grouped attention matched the reference implementation bitwise in both tested tensor layouts. The efficient SM75 backend of the installed PyTorch did not support `enable_gqa=True`. We also checked the final element layout. Both Arena variants passed ten consecutive normalization and residual iterations with a single buffer allocation.

## 2–3 MP resolutions

| Mode | 2 MP, s | 3 MP, s | 2 MP repeat, s |
|---|---:|---:|---:|
| Control, previous CUDA kernel port | 41.061 | 74.840 | 40.896 |
| Arena | 38.324 | | |
| Attention | 38.225 | | |
| Arena + Attention | 41.428 | 73.479 | 38.705 |
| Compact Arena + Attention | 43.139 | 76.059 | 41.036 |

| Mode | GPU peak at 2 MP, MiB | GPU peak at 3 MP, MiB | GPU peak in 2 MP repeat, MiB |
|---|---:|---:|---:|
| Control | 7657 | 7228 | 6885 |
| Arena | 7458 | | |
| Attention | 7522 | | |
| Arena + Attention | 7740 | 7723 | 6954 |
| Compact Arena + Attention | 7654 | 7533 | 7659 |

In the high-resolution series, all 16 experimental PNGs (including warm-up and profiling runs) matched their corresponding images among five control PNGs. At 2 MP, peak active PyTorch tensor memory was 1079.6 MiB for the control and Attention, 1104.0 MiB for Arena, and 1012.1 MiB for Compact Arena + Attention. At 3 MP, the corresponding peaks were 1611.2 MiB for the control, 1647.7 MiB for Arena + Attention and 1510.0 MiB for the compact variant. After each task, the ComfyUI API's estimate of allocator memory in use returned to 11.7 MiB. The reserved Arena buffer was allocated once per sampling run (183.80 MiB at 2 MP and 275.48 MiB at 3 MP), and its views served 224 blocks in each task. In compact mode, the buffer size was halved (91.90 and 137.74 MiB), and PyTorch peak active memory fell by around 6.2% across all three resolutions. When returning from 3 MP to 2 MP, the peak returned to 1012.1 MiB. Peak memory in use on the entire GPU did not decrease substantially in these series.

At 2 MP, Arena and Attention separately were around 6.7–6.9% faster than the control. Combining them yielded a 1.8% speedup at 3 MP and 5.4% on the 2 MP repeat. The compact variant was 5.1% slower at 2 MP and 1.6% slower at 3 MP, with nearly the same time as the control on the 2 MP repeat. Experiments ran sequentially, and background system load and graphics settings changed during the series. Consequently, the kernels alone cannot account for small performance differences or for absolute VRAM peaks. Buffer release and matching results were verified in this set. Establishing long-term memory stability requires a longer series.

## CUDA trace of a warm step at 1 MP

We use the profiled frame to analyze operations and exclude its duration from ordinary generation timings.

| Mode | CUDA kernels | cudaMallocAsync | cudaFreeAsync | GPU kernel time, ms | RAM → VRAM, GB |
|---|---:|---:|---:|---:|---:|
| Control | 1570 | 2111 | 2110 | 1870.37 | 1.399 |
| Arena | 1570 | 1999 | 1998 | 1730.47 | 1.815 |
| Attention | 1542 | 2083 | 2082 | 1730.89 | 1.531 |
| Arena + Attention | 1542 | 1971 | 1970 | 1747.50 | 1.569 |
| Compact Arena + Attention | 1542 | 1971 | 1970 | 2092.95 | 1.059 |

Arena removes 112 allocation calls and 112 free calls per step (four intermediate buffers × 28 blocks). Attention removes another 28 calls of each kind and 28 CUDA kernel launches per step. The combined variant reduces allocations by 140 (6.63%). In one trace, the compact variant transferred 1.059 GB via explicit HtoD copies compared with 1.399 GB for the control, a 24.3% reduction. However, the sum of compute kernel durations increased. Dynamic VRAM manages residency based on available memory, which may have changed due to background load. A separate series has yet to confirm a sustained reduction in PCIe traffic. K/V replication was entirely internal to the GPU, so eliminating it affects the size of temporary tensors on the GPU itself.

## Separate 1 MP series

At 896 × 1152, we used four seeds (26000–26003), with a separate ComfyUI process per variant. The first frame includes loading. The median in the table is calculated from three new warm frames. CUDA profiling was disabled for these tasks. The changes to background graphics settings were already in place before this series started.

| Mode | First frame, s | Warm frames, s | Median, s | Maximum VRAM in warm frames, MiB | Median PyTorch peak allocated, MiB |
|---|---:|---|---:|---:|---:|
| Control | 20.163 | 15.918 / 16.045 / 16.328 | 16.045 | 7590 | 567.7 |
| Arena | 20.143 | 15.525 / 16.496 / 21.836 | 16.496 | 7638 | 580.4 |
| Attention | 20.354 | 16.031 / 16.233 / 16.876 | 16.233 | 7603 | 567.7 |
| Compact Arena + Attention | 20.427 | 17.135 / 17.277 / 16.824 | 17.135 | 7636 | 532.6 |

All 12 experimental PNGs (four seeds for each of the three variants) matched their corresponding images among four reference PNGs. The compact variant used a single 47.74 MiB buffer for 224 blocks and reduced peak active PyTorch tensor memory by 35.05 MiB (6.2%). Peak VRAM use on the entire GPU remained around 7.4 GiB. The 1 MP series did not establish a generation speedup.

## System conditions

The background graphics load changed during the experiments. Measured VRAM use between test processes decreased from approximately 2.6 GiB to 1167 MiB and reached 695 MiB at the final check after the tests. The contribution of individual changes was not isolated. Windows Desktop Window Manager remained active.

## Reproduction

The Arena, CUDA residual and SM75 attention prototypes, their probes, launcher, benchmark script and API and PNG verification were part of the historical unpublished laboratory environment. The tables above document the measured results of that environment.
