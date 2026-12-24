"""Exercise the actual Comfy attention dispatcher and both supported tensor layouts."""

import argparse
import sys
from pathlib import Path

import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--comfy-root", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(args.comfy_root.resolve()))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes/ComfyUI-WAN-SM75"))
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location(
    "sm75_wan_node",
    Path(__file__).resolve().parents[1] / "nodes/ComfyUI-WAN-SM75/__init__.py",
)
node = module_from_spec(spec)
sys.modules[spec.name] = node
spec.loader.exec_module(node)
from comfy.ldm.modules import attention as attn
from kernels import grouped

make_override = node.make_override


def run(h, n):
    calls = []

    def record(*args):
        calls.append(args[-1])
        return grouped(*args)

    hook = make_override(record)
    q, k, v = [
        torch.randn((1, n, h * 128), device="cuda", dtype=torch.float16)
        for _ in range(3)
    ]

    def invoke(override, key, value):
        opts = {"block_type": "double"}
        if override is not None:
            opts["optimized_attention_override"] = override
        inputs = [attn.AttentionTensorContainer(t) for t in (q, key, value)]
        return attn.attention_pytorch(*inputs, heads=h, transformer_options=opts)

    def same(a, b):
        return torch.equal(a.view(torch.int16), b.view(torch.int16))

    ref = invoke(None, k, v)
    for _ in range(2):
        assert same(invoke(hook, k, v), ref)
    assert same(
        invoke(hook, k[:, :512], v[:, :512]), invoke(None, k[:, :512], v[:, :512])
    )
    assert calls == [129 if h == 24 else 128] * 2
    # Deliberately wrong data, returned by a test double only.
    errors = []

    def broken(*args):
        errors.append(True)
        return torch.zeros_like(q)

    reject = make_override(broken)
    for _ in range(2):
        assert same(invoke(reject, k, v), ref)
    assert len(errors) == 1
    print("verified dispatcher and mismatch fallback", h, n, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.manual_seed(22001)
    with torch.inference_mode():
        run(24, 5400)
        run(40, 14688)
