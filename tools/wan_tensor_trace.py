"""Record WAN DiT, latent and decoded VAE tensor hashes for an equality test.

Copy as __init__.py in a temporary ComfyUI custom node. Set WAN_TRACE_LOG to
a new absolute JSONL path before each single-job process. The device-to-host
checks affect timing. Use the same graph with stock and optimized attention.
"""

import functools
import hashlib
import json
import os
from pathlib import Path

import nodes
import torch
from comfy.ldm.wan import model as wan

NODE_CLASS_MAPPINGS = {}
target = os.environ.get('WAN_TRACE_LOG')
if target:
    def digest(tensor):
        return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest()

    def record(data):
        with Path(target).open('a', encoding='utf-8') as out:
            out.write(json.dumps(data) + '\n')

    forward = wan.WanModel.forward
    decode = nodes.VAEDecodeTiled.decode
    @functools.wraps(forward)
    def traced_forward(self, x, timestep, context, *args, **kwargs):
        inputs = {name: digest(tensor) for name, tensor in [('x', x), ('timestep', timestep), ('context', context)]
                  if isinstance(tensor, torch.Tensor)}
        value = forward(self, x, timestep, context, *args, **kwargs)
        record({'dit_input': inputs, 'dit': digest(value)})
        return value

    @functools.wraps(decode)
    def traced_decode(self, vae, samples, **kwargs):
        latent = digest(samples['samples'])
        result = decode(self, vae, samples, **kwargs)
        record({'latent': latent, 'vae_frames': [digest(frame) for frame in result[0]]})
        return result

    wan.WanModel.forward = traced_forward
    nodes.VAEDecodeTiled.decode = traced_decode
