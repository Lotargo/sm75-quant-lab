"""Reproduce the official Krea 2 cloud benchmark on one GPU.

This historical harness pins the measured revisions and applies the same Linux
ABI adaptation used during the experiment. Run in a fresh Colab or Kaggle VM.
"""

import concurrent.futures
import hashlib
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

IS_KAGGLE = Path("/kaggle/working").is_dir()
ROOT = Path("/tmp/sm75-cloud" if IS_KAGGLE else "/content/sm75-cloud")
RESULT = Path("/kaggle/working/cloud_results") if IS_KAGGLE else ROOT / "results"
COMFY, LAB = ROOT / "ComfyUI", ROOT / "sm75-quant-lab"
ASSETS = ROOT / "assets"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONUNBUFFERED": "1",
       "HF_XET_HIGH_PERFORMANCE": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1"}
HF_REPO = "Comfy-Org/Krea-2"
HF_REV = "1171f4dc7e325bf3734586942e737872506c73e1"
COMFY_REV = "e99239bf30d448c613b640a05e352dfe41d3834f"
LAB_REV = "17ddb554dc25684a397365d247133790cfce9ec1"
NODE_REV = "e00a07c94c7cdf8477e3ba1b6de1e223f0a9b067"
CUTLASS_REV = "da5e086dab31d63815acafdac9a9c5893b1c69e2"
ASSET_SPEC = {
    "diffusion_models/krea2_turbo_bf16.safetensors": (26283332608, "78bbf8f4165eda19cea3cb06c78089221932a39e2eed8af9da741f942c47ffb3"),
    "diffusion_models/krea2_turbo_fp8_scaled.safetensors": (13141730784, "eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1"),
    "text_encoders/qwen3vl_4b_fp8_scaled.safetensors": (5242467968, "54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094"),
    "vae/qwen_image_vae.safetensors": (253806246, "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
}
MODELS = {"bf16": "krea2_turbo_bf16.safetensors", "fp8": "krea2_turbo_fp8_scaled.safetensors",
          "int8": "krea2_turbo-int8-ours.safetensors", "w4a4": "krea2_turbo-w4a4-ours.safetensors"}
ENCODER = "qwen3vl_4b-INT8-ConvRot.safetensors"
SEEDS = [27000, 27001, 27002, 27003]
PROMPT = ("Photograph of a mountain railway station after rain, an old red locomotive waiting by a stone "
          "platform, misty evergreen forest and warm morning light, realistic materials, high detail.")
START = time.monotonic()


def log(*args):
    print(f"[{time.monotonic()-START:7.1f}s]", *args, flush=True)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def command(args, logfile=None, cwd=None, timeout=None, env=ENV):
    args = [str(x) for x in args]
    if logfile is None:
        subprocess.run(args, cwd=cwd, env=env, check=True, timeout=timeout)
    else:
        log("RUN", logfile.name)
        with logfile.open("w", encoding="utf-8") as handle:
            try:
                subprocess.run(args, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT,
                               check=True, timeout=timeout)
            except BaseException:
                print(logfile.read_text(encoding="utf-8", errors="replace")[-6000:], flush=True)
                raise


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clone_at(url, destination, revision):
    if not (destination / ".git").exists():
        destination.mkdir(parents=True, exist_ok=True)
        command(["git", "init", "-q", destination])
        command(["git", "-C", destination, "remote", "add", "origin", url])
        command(["git", "-C", destination, "fetch", "-q", "--depth", "1", "origin", revision])
        command(["git", "-C", destination, "checkout", "-q", "--detach", "FETCH_HEAD"])
    actual = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise RuntimeError(f"Unexpected source revision {destination}: {actual}")


def install_environment():
    clone_at("https://github.com/Comfy-Org/ComfyUI.git", COMFY, COMFY_REV)
    clone_at("https://github.com/Lotargo/sm75-quant-lab.git", LAB, LAB_REV)
    venv = ROOT / "venv"
    python = venv / "bin/python"
    if not python.is_file():
        command([sys.executable, "-m", "venv", "--system-site-packages", "--without-pip", venv])
    # Colab's managed Python can lack ensurepip; the host pip can target this venv directly.
    installer = [sys.executable, "-m", "pip", "--python", python, "install",
                 "--disable-pip-version-check", "--no-cache-dir"]
    ready = ROOT / "environment-ready.json"
    if not ready.is_file():
        command([*installer,
                 "--index-url", "https://download.pytorch.org/whl/cu130",
                 "--extra-index-url", "https://pypi.org/simple",
                 "torch==2.13.0+cu130", "torchvision==0.28.0+cu130"], RESULT / "install-torch.log", timeout=900)
        constraints = ROOT / "constraints.txt"
        constraints.write_text("torch==2.13.0+cu130\ntorchvision==0.28.0+cu130\ntransformers==5.16.1\n"
                               "tokenizers==0.23.2\nsafetensors==0.8.0\n", encoding="utf-8")
        command([*installer,
                 "-r", COMFY / "requirements.txt", "-c", constraints,
                 "transformers==5.16.1", "tokenizers==0.23.2", "safetensors==0.8.0", "protobuf>=7.36.1"],
                RESULT / "install-comfy.log", timeout=900)
        ready.write_text("{}\n", encoding="utf-8")
    check = '''import json,torch,comfy_kitchen,sys,psutil
from importlib.metadata import version
assert torch.cuda.is_available() and str(torch.__version__) == '2.13.0+cu130'
print(json.dumps({'python':sys.version,'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),
'torch':str(torch.__version__),'cuda':torch.version.cuda,'ram_bytes':psutil.virtual_memory().total,
'torch_abi':int(torch._C._GLIBCXX_USE_CXX11_ABI),'torch_root':str(__import__('pathlib').Path(torch.__file__).parent),
'comfy_kitchen':version('comfy-kitchen'),'transformers':version('transformers'),
'backends':comfy_kitchen.list_backends()},default=str))'''
    info = json.loads(subprocess.check_output([str(python), "-c", check], env=ENV, text=True).splitlines()[-1])
    info["driver"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit",
                                               "--format=csv,noheader"], text=True).strip().splitlines()
    info.update(comfy_revision=COMFY_REV, lab_revision=LAB_REV, hf_revision=HF_REV,
                nvcc=subprocess.getoutput("nvcc --version").splitlines()[-1], disk_free=shutil.disk_usage(ROOT).free)
    dump(RESULT / "environment.json", info)
    log("GPU", info["gpu"], "CAP", info["capability"], "TORCH", info["torch"], "DISK", round(info["disk_free"]/1e9, 1))
    return python, info


def fetch_assets():
    from huggingface_hub import hf_hub_download

    def fetch(relative):
        target = ASSETS / relative
        size, expected = ASSET_SPEC[relative]
        if not target.is_file() or target.stat().st_size != size:
            log("DOWNLOAD", relative)
            hf_hub_download(HF_REPO, filename=relative, revision=HF_REV, local_dir=ASSETS, token=False)
        assert target.stat().st_size == size, relative
        observed = sha(target)
        if observed != expected:
            raise RuntimeError(f"Source SHA mismatch: {relative}")
        log("SOURCE VERIFIED", relative, size)
        return relative, {"bytes": size, "sha256": observed}

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        records = dict(pool.map(fetch, ASSET_SPEC))
    dump(RESULT / "sources.json", records)


def link_assets():
    for relative in ASSET_SPEC:
        if relative.startswith("text_encoders/"):
            continue
        dest = COMFY / "models" / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.symlink_to(ASSETS / relative)


def convert_models(python):
    source = ASSETS / "diffusion_models" / MODELS["bf16"]
    diffusion = COMFY / "models/diffusion_models"
    encoder = COMFY / "models/text_encoders" / ENCODER
    encoder.parent.mkdir(parents=True, exist_ok=True)
    records = {}
    for mode in ("w4a4", "int8"):
        target = diffusion / MODELS[mode]
        if not target.is_file():
            command([python, LAB / "tools/quantize.py", source, target, "--architecture", "krea2",
                     "--format", mode, "--device", "cuda"], RESULT / f"convert-{mode}.log", timeout=900)
        records[mode] = {"bytes": target.stat().st_size, "sha256": sha(target)}
        log("CONVERTED", mode, records[mode]["sha256"][:12], records[mode]["bytes"])
    if not encoder.is_file():
        command([python, LAB / "tools/convert_encoder.py", ASSETS / "text_encoders/qwen3vl_4b_fp8_scaled.safetensors",
                 encoder], RESULT / "convert-encoder.log", timeout=900)
    records["encoder"] = {"bytes": encoder.stat().st_size, "sha256": sha(encoder)}
    dump(RESULT / "converted.json", records)


def build_linux_extension(python, info):
    """Adapt only the platform ABI, leaving the runtime and equality guards intact."""
    if info["capability"] != [7, 5]:
        return False
    if not shutil.which("nvcc"):
        raise RuntimeError("CUDA toolkit is unavailable on the VM")
    node = COMFY / "custom_nodes/ComfyUI-Krea2-SM75"
    clone_at("https://github.com/Lotargo/ComfyUI-Krea2-SM75.git", node, NODE_REV)
    cutlass = ROOT / "cutlass"
    clone_at("https://github.com/NVIDIA/cutlass.git", cutlass, CUTLASS_REV)
    for name in ("grouped", "edge", "blocks"):
        source = node / "cuda" / f"{name}.cu"
        code = source.read_text(encoding="utf-8")
        source.write_text(code.replace('__declspec(dllexport)', '__attribute__((visibility("default")))'), encoding="utf-8")
    libraries = {"grouped.py": "grouped", "edge_ops.py": "edge", "block_ops.py": "blocks"}
    for name, library in libraries.items():
        source = node / name
        code = source.read_text(encoding="utf-8")
        # A same-basename grouped.so shadows grouped.py as a Python extension on Linux.
        code = code.replace(f"{library}.dll", f"lib{library}_sm75.so")
        code = code.replace(f'"{library}.so"', f'"lib{library}_sm75.so"')
        source.write_text(code, encoding="utf-8")
        old_library = node / f"{library}.so"
        if old_library.exists():
            old_library.rename(node / f"lib{library}_sm75.so")
    torch = Path(info["torch_root"])
    common = ["nvcc", "-arch=sm_75", "-std=c++20", "-O3", "--shared", "-Xcompiler=-fPIC"]
    grouped = common + ["--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-v",
                        f"-D_GLIBCXX_USE_CXX11_ABI={info['torch_abi']}", f"-I{torch/'include'}",
                        f"-I{cutlass/'include'}", f"-L{torch/'lib'}", "-lc10", "-ltorch_cpu", "-lc10_cuda",
                        "-Xlinker=-rpath", f"-Xlinker={torch/'lib'}"]
    for name, flags in (("grouped", grouped), ("edge", common + ["--fmad=false"]), ("blocks", common + ["--fmad=false"])):
        command([*flags, node / "cuda" / f"{name}.cu", "-o", node / f"lib{name}_sm75.so"],
                RESULT / f"build-{name}.log", timeout=600)
    check = '''import sys,torch
import torch.nn.functional as F
sys.path.insert(0,sys.argv[1]);import block_ops as ops
torch.manual_seed(478);passed=0
with torch.inference_mode():
 for shape in ((1,48,96,128),(12,42,2560),(1,4074,6144),(1,8106,6144),(1,12194,6144)):
  d=shape[-1];w=torch.randn(d,dtype=torch.float32,device='cuda')*.1+1
  for magnitude in (.03,1.,32.):
   x=torch.randn(shape,dtype=torch.float16,device='cuda')*magnitude
   ref=F.rms_norm(x.float(),(d,),weight=w,eps=1e-5).to(x.dtype)
   assert torch.equal(ref.view(torch.int16),ops.rmsnorm(x,w,1e-5).view(torch.int16));passed+=1
   if len(shape)==3:
    scale=torch.randn((shape[0],1,d),dtype=x.dtype,device=x.device)*.1
    shift=torch.randn_like(scale)*.1;gate=torch.randn_like(scale)*.1;a=torch.randn_like(x)
    assert torch.equal(((1+scale)*ref+shift).view(torch.int16),ops.rms_affine(x,w,scale,shift,1e-5).view(torch.int16));passed+=1
    assert torch.equal((x+gate*a).view(torch.int16),ops.gated_residual(x,a,gate).view(torch.int16));passed+=1
    del scale,shift,gate,a
   del x,ref
  del w
assert passed==39
print('39 exact synthetic FP16 comparisons')'''
    command([python, "-c", check, node], RESULT / "block-probe.log", timeout=180)
    dump(RESULT / "linux-extension.json", {"commit": NODE_REV, "cutlass": CUTLASS_REV,
         "libraries": {name: sha(node / f"lib{name}_sm75.so") for name in ("grouped", "edge", "blocks")},
         "synthetic_exact": 39})
    log("SM75 Linux extension built; 39 exact comparisons")
    return True


def graph(model, width, height):
    return {
      "1": {"class_type":"UNETLoader","inputs":{"unet_name":model,"weight_dtype":"default"}},
      "2": {"class_type":"CLIPLoader","inputs":{"clip_name":ENCODER,"type":"krea2","device":"default"}},
      "3": {"class_type":"VAELoader","inputs":{"vae_name":"qwen_image_vae.safetensors"}},
      "4": {"class_type":"CLIPTextEncode","inputs":{"clip":["2",0],"text":PROMPT}},
      "5": {"class_type":"CLIPTextEncode","inputs":{"clip":["2",0],"text":""}},
      "6": {"class_type":"EmptyLatentImage","inputs":{"width":width,"height":height,"batch_size":1}},
      "7": {"class_type":"KSampler","inputs":{"seed":SEEDS[0],"steps":8,"cfg":1.0,"sampler_name":"euler",
                               "scheduler":"simple","denoise":1.0,"model":["1",0],"positive":["4",0],
                               "negative":["5",0],"latent_image":["6",0]}},
      "8": {"class_type":"VAEDecode","inputs":{"samples":["7",0],"vae":["3",0]}},
      "9": {"class_type":"SaveImage","inputs":{"images":["8",0],"filename_prefix":"cloud-bench"}},
    }


def wait_ready(process, port):
    for _ in range(150):
        if process.poll() is not None:
            raise RuntimeError(f"ComfyUI exited {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/system_stats", timeout=2) as response:
                return json.load(response)
        except OSError:
            time.sleep(2)
    raise TimeoutError("ComfyUI startup timed out")


def monitor_gpu(path):
    handle = path.open("w", encoding="utf-8")
    proc = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,name,memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                             "--format=csv", "--loop-ms=500"], stdout=handle, stderr=subprocess.STDOUT)
    return proc, handle


def stop_monitor(monitor):
    proc, handle = monitor
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    handle.close()


def benchmark_case(python, mode, optimized, info, shapes=None, template_factory=graph, unet_precision="fp16"):
    case = mode + ("-sm75" if optimized else "-stock")
    run_root = ROOT / "runs" / case
    for folder in ("input", "output", "temp", "user"):
        (run_root / folder).mkdir(parents=True, exist_ok=True)
    log_path = RESULT / f"{case}-server.log"
    env = dict(ENV)
    env["KREA2_SM75_DISABLE"] = "0" if optimized else "1"
    env.pop("KREA2_SM75_BLOCKS_DISABLE", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    args = [str(python), "-u", "main.py", "--listen", "127.0.0.1", "--port", str(port),
            "--disable-auto-launch", "--offline", f"--{unet_precision}-unet", "--fp16-vae", "--use-pytorch-cross-attention"]
    for folder in ("input", "output", "temp", "user"):
        args += [f"--{folder}-directory", str(run_root / folder)]
    # ComfyUI detects native FP8 support on Ada. Keep the same arguments on Turing.
    log("START CASE", case)
    with log_path.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(args, cwd=COMFY, env=env, stdout=handle, stderr=subprocess.STDOUT)
        monitor = monitor_gpu(RESULT / f"{case}-gpu.csv")
        try:
            wait_ready(process, port)
            if optimized:
                startup = log_path.read_text(encoding="utf-8", errors="replace")
                if "ready, guarded FP16 attention" not in startup or "ready, guarded FP16 block operations" not in startup:
                    raise RuntimeError("SM75 extension did not initialize")
            if shapes is None:
                shapes = [("1mp", 896, 1152, SEEDS)]
                if mode == "w4a4":
                    shapes += [("2mp", 1232, 1632, [27010]), ("3mp", 1504, 2000, [27020])]
            for label, width, height, seeds in shapes:
                kind = f"{case}-{label}"
                template = RESULT / f"{kind}-graph.json"
                report = RESULT / f"{kind}.json"
                dump(template, template_factory(MODELS[mode], width, height))
                command([python, LAB / "tools/benchmark.py", "capture", "--url", f"http://127.0.0.1:{port}",
                         "--graph", template, "--output-dir", run_root / "output", "--report", report,
                         "--seeds", *seeds], RESULT / f"{kind}-capture.log", timeout=900)
                data = json.loads(report.read_bytes())
                times = [r["job_seconds"] for r in data["runs"]]
                log("CASE DONE", kind, times)
            images = sorted((run_root / "output").rglob("*.png"))
            image_dir = RESULT / "images" / case
            image_dir.mkdir(parents=True, exist_ok=True)
            for path in images:
                shutil.copyfile(path, image_dir / path.name)
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            stop_monitor(monitor)
    if optimized:
        content = log_path.read_text(encoding="utf-8", errors="replace")
        log("SM75 DISPATCH", case, "attention", content.count("accelerated="), "blocks", content.count("block operations {"), "mismatch", content.count("mismatch"))


def summarize(errors):
    summary = {"errors": errors, "cases": {}, "kernel_pairs": {}}
    for path in sorted(RESULT.glob("*-?mp.json")):
        data = json.loads(path.read_bytes())
        runs = data["runs"]
        if not runs:
            continue
        times = [r["job_seconds"] for r in runs]
        summary["cases"][path.stem] = {"times": times, "first_s": times[0],
             "warm_median_s": statistics.median(times[1:]) if len(times) > 1 else None,
             "rgb_sha256": [r["outputs"][0]["rgb_sha256"][0] for r in runs]}
    for mode, resolution in [("int8", "1mp"), ("w4a4", "1mp"), ("w4a4", "2mp"), ("w4a4", "3mp"),
                             ("turbo-int8", "1mp"), ("turbo-w4a4", "1mp"),
                             ("turbo-w4a4", "2mp"), ("turbo-w4a4", "3mp")]:
        a = summary["cases"].get(f"{mode}-stock-{resolution}")
        b = summary["cases"].get(f"{mode}-sm75-{resolution}")
        if a is None or b is None:
            continue
        summary["kernel_pairs"][mode + "-" + resolution] = {"rgb_exact": [x == y for x,y in zip(a["rgb_sha256"],b["rgb_sha256"])],
             "complete_pair_count": len(a["rgb_sha256"]) == len(b["rgb_sha256"]),
             "control_s": a["warm_median_s"] or a["first_s"], "candidate_s": b["warm_median_s"] or b["first_s"]}
    dump(RESULT / "summary.json", summary)
    log("SUMMARY", json.dumps(summary, default=str))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    os.environ.update({k:v for k,v in ENV.items() if k.startswith(("HF_", "CUDA_VISIBLE_DEVICES"))})
    errors = {}
    # Downloads and package installation are independent. Model assets remain on ephemeral disk.
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        downloads = pool.submit(fetch_assets)
        python, info = install_environment()
        downloads.result()
    link_assets()
    convert_models(python)
    try:
        extension = build_linux_extension(python, info)
    except Exception as exc:
        errors["linux-extension"] = str(exc)
        log("EXTENSION BUILD ERROR", exc)
        extension = False
    for mode, optimized in [("w4a4", False), ("w4a4", True), ("int8", False), ("int8", True), ("fp8", False), ("bf16", False)]:
        if optimized and not extension:
            continue
        label = f"{mode}-{'sm75' if optimized else 'stock'}"
        try:
            benchmark_case(python, mode, optimized, info)
        except Exception as exc:
            errors[label] = str(exc)
            log("CASE ERROR", label, exc)
        summarize(errors)
    summary = json.loads((RESULT / "summary.json").read_bytes())
    summary["complete"] = True
    dump(RESULT / "summary.json", summary)
    log("FINISHED", "cases", len(summary["cases"]), "errors", errors)
    if not IS_KAGGLE:
        archive = ROOT / "results.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as out:
            for path in RESULT.rglob("*"):
                if path.is_file():
                    out.write(path, path.relative_to(RESULT))
        log("ARCHIVE", archive, archive.stat().st_size)


if __name__ == "__main__":
    main()
