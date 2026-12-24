"""Capture repeatable ComfyUI runs and compare their decoded output hashes.

Start the chosen ComfyUI mode, export a workflow in API format with SaveImage
or SaveVideo, and use capture on its local server. Repeat with the other mode.
The capture report records the graph hash, seed sequence, sampler timings,
cache events and output hashes. Compare reports on matching seeds afterward.
"""

import argparse
import asyncio
import copy
import hashlib
import json
import subprocess
import time
import uuid
from pathlib import Path

import aiohttp
from PIL import Image


def stable_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def graph_with_seed(template, seed, prefix):
    graph = copy.deepcopy(template)
    changed = 0
    for node in graph.values():
        inputs = node["inputs"]
        if node["class_type"] in ("KSampler", "KSamplerAdvanced"):
            key = "noise_seed" if node["class_type"] == "KSamplerAdvanced" else "seed"
            inputs[key] = seed
            changed += 1
        if node["class_type"] in ("SaveImage", "SaveVideo"):
            inputs["filename_prefix"] = prefix
    if not changed:
        raise ValueError("The workflow needs a KSampler or KSamplerAdvanced")
    return graph


def rgb_hashes(path):
    if path.suffix.lower() in (".mp4", ".webm", ".mov", ".mkv"):
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "json",
                    str(path),
                ]
            )
        )
        width, height = (probe["streams"][0][k] for k in ("width", "height"))
        stride = width * height * 3
        hashes = []
        with subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdout=subprocess.PIPE,
        ) as proc:
            while data := proc.stdout.read(stride):
                if len(data) != stride:
                    raise RuntimeError("Truncated decoded video")
                hashes.append(hashlib.sha256(data).hexdigest())
            if proc.wait() != 0:
                raise RuntimeError("Video decoding failed")
        if not hashes:
            raise RuntimeError("Empty video")
        return {"width": width, "height": height, "rgb_sha256": hashes}
    with Image.open(path) as im:
        rgb = im.convert("RGB")
        return {
            "width": rgb.width,
            "height": rgb.height,
            "rgb_sha256": [hashlib.sha256(rgb.tobytes()).hexdigest()],
        }


async def execute(session, url, template, seed, root):
    prompt_id = str(uuid.uuid4())
    client_id = str(uuid.uuid4())
    graph = graph_with_seed(template, seed, f"sm75-bench/{prompt_id}")
    elapsed_start = time.perf_counter()
    events = []
    async with session.ws_connect(
        url + "/ws", params={"clientId": client_id}, heartbeat=20
    ) as ws:
        async with session.post(
            url + "/prompt",
            json={"prompt": graph, "prompt_id": prompt_id, "client_id": client_id},
        ) as response:
            response.raise_for_status()
            if (await response.json())["prompt_id"] != prompt_id:
                raise RuntimeError("ComfyUI returned a different prompt ID")
        async with asyncio.timeout(1800):
            async for message in ws:
                if message.type != aiohttp.WSMsgType.TEXT:
                    continue
                value = json.loads(message.data)
                event, data = value["type"], value["data"]
                if data.get("prompt_id") != prompt_id:
                    continue
                if event in (
                    "execution_start",
                    "executing",
                    "execution_cached",
                    "execution_success",
                    "progress",
                ):
                    events.append(
                        {
                            "seconds": round(time.perf_counter() - elapsed_start, 6),
                            "event": event,
                            "node": data.get("node"),
                            "cached": data.get("nodes"),
                            "value": data.get("value"),
                        }
                    )
                if event in ("execution_error", "execution_interrupted"):
                    raise RuntimeError(data.get("exception_message", event))
                if event == "execution_success":
                    break
            else:
                raise RuntimeError("WebSocket closed before execution completed")
    for _ in range(50):
        async with session.get(url + "/history/" + prompt_id) as response:
            response.raise_for_status()
            record = (await response.json()).get(prompt_id)
        if record:
            break
        await asyncio.sleep(0.2)
    else:
        raise TimeoutError("Missing ComfyUI history")
    assert record["status"]["completed"] and record["status"]["status_str"] == "success"
    cached = {n for event in events if event["cached"] for n in event["cached"]}
    for node_id, node in graph.items():
        if node["class_type"] in ("KSampler", "KSamplerAdvanced") and node_id in cached:
            raise RuntimeError("Sampler result came from cache")
    outputs = []
    for node_id, output in record["outputs"].items():
        if graph.get(node_id, {}).get("class_type") not in ("SaveImage", "SaveVideo"):
            continue
        for items in output.values():
            if not isinstance(items, list):
                continue
            for entry in items:
                if not isinstance(entry, dict) or not entry.get("filename"):
                    continue
                path = (root / entry.get("subfolder", "") / entry["filename"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("Output path is outside the supplied root")
                outputs.append({"node": node_id, **rgb_hashes(path)})
    if not outputs:
        raise RuntimeError("No saved images or videos")
    start = next(r["seconds"] for r in events if r["event"] == "execution_start")
    end = next(r["seconds"] for r in events if r["event"] == "execution_success")
    return {
        "seed": seed,
        "job_seconds": round(end - start, 4),
        "events": events,
        "outputs": outputs,
    }


async def capture(args):
    template = json.loads(args.graph.read_bytes())
    seeds = args.seeds
    if len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds to prevent cached sampler outputs")
    root = args.output_dir.resolve()
    if args.report.exists():
        raise FileExistsError(args.report)
    report = {"graph_sha256": stable_digest(template), "seeds": seeds, "runs": []}
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=70)
    ) as session:
        async with session.get(args.url + "/queue") as response:
            response.raise_for_status()
            queue = await response.json()
        if queue["queue_running"] or queue["queue_pending"]:
            raise RuntimeError("ComfyUI is busy")
        for seed in seeds:
            row = await execute(session, args.url, template, seed, root)
            report["runs"].append(row)
            args.report.write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            print(seed, row["job_seconds"], flush=True)


def compare(args):
    base, fast = (json.loads(p.read_bytes()) for p in (args.base, args.candidate))
    if (
        base["seeds"] != fast["seeds"]
        or len(base["runs"]) != len(fast["runs"])
        or len(base["seeds"]) != len(base["runs"])
    ):
        raise ValueError("Reports must contain every matched seed")
    results = []
    for a, b, seed in zip(base["runs"], fast["runs"], base["seeds"], strict=True):
        assert a["seed"] == seed == b["seed"]
        # The API graph may contain different loader or patch-node IDs.
        oa = [{k: v for k, v in x.items() if k != "node"} for x in a["outputs"]]
        ob = [{k: v for k, v in x.items() if k != "node"} for x in b["outputs"]]
        results.append(
            {
                "seed": seed,
                "baseline_s": a["job_seconds"],
                "candidate_s": b["job_seconds"],
                "rgb_exact": oa == ob,
            }
        )
    print(
        json.dumps(
            {
                "same_api_graph": base["graph_sha256"] == fast["graph_sha256"],
                "pairs": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--url", default="http://127.0.0.1:8188")
    cap.add_argument("--graph", type=Path, required=True)
    cap.add_argument("--output-dir", type=Path, required=True)
    cap.add_argument("--report", type=Path, required=True)
    cap.add_argument(
        "--seeds", type=int, nargs="+", default=[26000, 26001, 26002, 26003, 26004]
    )
    cmp = sub.add_parser("compare")
    cmp.add_argument("base", type=Path)
    cmp.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        asyncio.run(capture(args))
    else:
        compare(args)
