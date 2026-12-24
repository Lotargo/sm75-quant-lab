import json
import sys
from pathlib import Path
from statistics import median

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes/ComfyUI-WAN-SM75"))
from kernels import grouped


def compare(n, m, h):
    q, k, v = [
        torch.randn((1, s, h * 128), device="cuda", dtype=torch.float16)
        for s in (n, m, m)
    ]

    def launch(t):
        if t:
            return grouped(q, k, v, h, t)
        a, b, c = [x.view(1, -1, h, 128).transpose(1, 2) for x in (q, k, v)]
        return (
            torch.nn.functional.scaled_dot_product_attention(a, b, c)
            .transpose(1, 2)
            .reshape(q.shape)
        )

    ref = launch(0)
    times = {0: []}
    diff = {}
    for t in (32, 64, 128, 129, 130, 131):
        out = launch(t)
        diff[t] = (out.view(torch.int16) != ref.view(torch.int16)).sum().item()
        if diff[t] == 0:
            times[t] = []
    del ref, out
    for i in range(8):
        for t in list(times) if i % 2 == 0 else list(reversed(times)):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            out = launch(t)
            end.record()
            end.synchronize()
            times[t].append(start.elapsed_time(end))
            del out
    ms = {t: round(median(v), 4) for t, v in times.items()}
    print(n, m, h, diff, ms, flush=True)
    return {"shape": [n, m, h], "diff": diff, "ms": ms, "times": times}


with torch.inference_mode():
    torch.manual_seed(22001)
    rows = []
    for args in [
        (5400, 5400, 24),
        (5400, 512, 24),
        (5400, 82, 24),
        (4212, 4212, 40),
        (4212, 512, 40),
        (14688, 512, 40),
        (14688, 14688, 40),
    ]:
        rows.append(compare(*args))
        Path("sweep.json").write_text(json.dumps(rows, indent=2))
