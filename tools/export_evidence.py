"""Export only the numeric, model-name and hash evidence needed by the report.

Source is the original local laboratory. No images, prompts, model files,
activation tensors or environment paths are exported.
"""

import argparse
import hashlib
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("lab", type=Path)
args = parser.parse_args()
lab = args.lab.resolve()
repo = Path(__file__).resolve().parents[1]
evidence_dir = repo / "evidence"


def read(name):
    return json.loads((lab / name).read_bytes())


def write(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def compact_runs(data):
    keys = (
        "mode",
        "stage",
        "scene",
        "seed",
        "steps",
        "warmup",
        "job_seconds",
        "sampler_seconds",
        "cached_nodes",
        "pixel_sha256",
    )
    return {"runs": [{k: row[k] for k in keys if k in row} for row in data["runs"]]}


def compact_gguf(data):
    return {
        "parameters": {
            k: data["parameters"][k]
            for k in (
                "width",
                "height",
                "steps",
                "warmup_steps",
                "cfg",
                "sampler",
                "scheduler",
                "seeds",
                "lora",
            )
        },
        "variants": {
            name: {
                **{
                    k: v
                    for k, v in item.items()
                    if k
                    in (
                        "file",
                        "loader",
                        "median_job_seconds",
                        "median_sampler_seconds",
                        "median_step_seconds",
                    )
                },
                **compact_runs(item),
            }
            for name, item in data["variants"].items()
        },
    }


def compact_sdxl(data):
    """Keep the timed UNet trials separate from warm-up and profiling runs."""
    fields = (
        "mode",
        "seed",
        "unet_calls",
        "job_seconds",
        "sampler_seconds",
        "pixel_sha256",
    )
    return {
        "runs": [
            {key: run[key] for key in fields}
            for run in data["results"]
            if run["case"] == "measurement" and run["status"] == "success"
        ]
    }


def compact_ui(data):
    return {
        "note": (
            "Interactive ComfyUI runs with varying models, encoders, step counts, prompts and cache states. These observations cannot isolate the effect of the container."
        ),
        "runs": [
            {
                k: r[k]
                for k in (
                    "model",
                    "encoder",
                    "parameters",
                    "job_seconds",
                    "cached_nodes",
                )
            }
            for r in data["runs"]
        ],
    }


weight_run = "runs/backto2k-w4a4-20261221/"
copies = {
    "results/2026-12-10-moody-krea-comfy-fp16.json": "fp16-accumulation",
    "results/2026-12-10-nvidia-driver-settings.json": "driver-settings",
    "runs/krea2-int8-20261220-153536/verify-q4.json": "q4-verification",
    "runs/krea2-int8-20261220-153536/conversions.json": "q8cr-conversion",
    "runs/model-q8cr-20261220-163418/results.json": "model-conversion",
    "runs/native-convrot-20261220-170238/repacked.json": "native-repack",
    "runs/qwen3vl-int8-20261220-171149/result.json": "encoder",
    "runs/qwen-vae-20261220-171911/measurements.json": "qwen-vae",
    "runs/tensorrt-wan-krea-20261220-172822/krea_mlp_results.json": "tensorrt-mlp",
    "runs/krea2-v40-bf16-20261220/weight_errors.json": "bf16-weight-errors",
    "runs/krea2-v40-bf16-20261220/block0_errors.json": "bf16-mlp-errors",
    "runs/krea2-turbo-f32-20261220/precision.json": "f32-precision",
    "runs/krea2-w4a4-20261220/probe.json": "w4a4-mlp",
    "runs/krea2-pre-unlock-20261220/summary.json": "pre-unlock",
    "runs/krea2-post-unlock-20261220/summary.json": "post-unlock",
    "runs/krea2-post-unlock-20261220/paired-results.json": "driver-pairs",
    "runs/krea2-w4a4-fused-20261220/summary.json": "w4a4-fusion",
    "results/krea2-weight-residency-20261220.json": "weight-residency",
    "results/krea2-exact-attention-sm75-20261221.json": "krea-attention",
    "results/krea2-moody-sm75-20261221.json": "moody-attention",
    "results/wan22-attention-sm75-20261221.json": "wan-attention",
    "runs/juggernaut-xl-ragnarok-fp16vae-20261220/quality_comparison.json": "sdxl-vae",
    weight_run + "weight-validation.json": "backto2k-weight-errors",
    weight_run + "moody-int8-verified.json": "moody-int8-source-errors",
    weight_run
    + "public-converter-verification.json": "backto2k-converter-verification",
}
transforms = {
    "runs/juggernaut-xl-quant-20261220/summary.json": ("sdxl-unet-1mp", compact_sdxl),
    "runs/juggernaut-xl-quant-20261220/highres/summary.json": (
        "sdxl-unet-3mp",
        compact_sdxl,
    ),
    "runs/krea2-int8-20261220-153536/measurements.json": (
        "gguf-benchmark",
        compact_gguf,
    ),
    "runs/native-convrot-20261220-170238/observed_ui_runs.json": (
        "ui-observations",
        compact_ui,
    ),
    "runs/krea2-v40-bf16-20261220/comparison.json": ("bf16-renders", compact_runs),
    "runs/krea2-w4a4-20261220/comparison.json": (
        "moody-w4a4-via-int8-renders",
        compact_runs,
    ),
    "runs/krea2-turbo-f32-20261220/comparison.json": ("f32-renders", compact_runs),
    "runs/tensorrt-wan-krea-20261220-172822/integration_v1_results.json": (
        "tensorrt-renders",
        compact_runs,
    ),
}
manifest = []


def record(path, label, transform=None):
    original = lab / path
    payload = read(path)
    if transform is not None:
        payload = transform(payload)
    name = label + ".json"
    out = evidence_dir / name
    write(out, payload)
    manifest.append(
        {
            "original": path,
            "original_sha256": hashlib.sha256(original.read_bytes()).hexdigest(),
            "export": name,
            "filtered": transform is not None,
        }
    )


for path, label in copies.items():
    record(path, label)
for path, (label, transform) in transforms.items():
    record(path, label, transform)

# Narrative reports are edited and translated separately. Keep their source
# hashes and public aliases without copying private lab paths or text back.
index = evidence_dir / "manifest.json"
for entry in json.loads(index.read_bytes()):
    name = entry["export"]
    if name is None or name.endswith(".md"):
        if name:
            for field in ("export", "export_ru"):
                if not (evidence_dir / entry[field]).is_file():
                    raise FileNotFoundError(entry[field])
        manifest.append(entry)
write(index, manifest)
print(f"Indexed {len(manifest)} source records")
