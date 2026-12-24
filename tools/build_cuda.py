"""Build the lab's CUDA extensions from the checked PyTorch/CUTLASS headers."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutlass", type=Path, required=True, help="CUTLASS pinned source directory"
    )
    parser.add_argument("--component", choices=("krea2", "wan", "all"), default="all")
    args = parser.parse_args()
    windows = os.name == "nt"
    if (not windows and sys.platform != "linux") or str(torch.__version__) != "2.13.0+cu130":
        raise RuntimeError("Use Windows or Linux with PyTorch 2.13.0+cu130")
    if not (args.cutlass / "include/cutlass/cutlass.h").is_file():
        raise FileNotFoundError("CUTLASS header tree not found")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("CUDA Toolkit 13.0 (nvcc) is required")
    if windows and not shutil.which("cl"):
        raise RuntimeError(
            "Use an x64 Visual Studio developer shell with CUDA Toolkit 13.0"
        )
    include = Path(torch.__file__).resolve().parent
    common = [nvcc, "-arch=sm_75", "-std=c++20", "-O3", "--shared"]
    common += ["-Xcompiler", "/MD"] if windows else ["-Xcompiler=-fPIC"]
    cutlass = common + [
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "-Xptxas=-v",
        f"-I{include / 'include'}",
        f"-I{args.cutlass.resolve() / 'include'}",
        f"-L{include / 'lib'}",
        "-lc10",
        "-ltorch_cpu",
        "-lc10_cuda",
    ]
    if not windows:
        cutlass += [
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            "-Xlinker=-rpath",
            f"-Xlinker={include / 'lib'}",
        ]
    def library(name):
        return f"{name}.dll" if windows else f"lib{name}_sm75.so"
    jobs = []
    if args.component in ("krea2", "all"):
        node = ROOT / "nodes/ComfyUI-Krea2-SM75"
        jobs.extend(
            [
                (cutlass, "grouped.cu", node / library("grouped")),
                (common + ["--fmad=false"], "edge.cu", node / library("edge")),
                (common + ["--fmad=false"], "blocks.cu", node / library("blocks")),
            ]
        )
    if args.component in ("wan", "all"):
        jobs.append((cutlass, "wan.cu", ROOT / "nodes/ComfyUI-WAN-SM75" / library("wan")))
    for command, src, target in jobs:
        subprocess.run(
            [*command, str(ROOT / "cuda" / src), "-o", str(target)], check=True
        )
        print(target)


if __name__ == "__main__":
    main()
