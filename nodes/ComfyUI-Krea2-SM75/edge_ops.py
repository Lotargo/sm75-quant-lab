import ctypes as ct
import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("This benchmark requires Python assertions")

import torch

dll = ct.CDLL(str(Path(__file__).with_name("edge.dll" if os.name == "nt" else "libedge_sm75.so")))
p = ct.c_void_p
i = ct.c_int
dll.project.argtypes = [p, p, p, p, i, i, ct.c_float, i, p]
dll.gated.argtypes = [p, p, i, p]
dll.project.restype = dll.gated.restype = i


def norm_rope(x, scale, freq, eps, form):
    n = x.shape[1]
    h = x.shape[2] // 128
    assert x.shape == (1, n, 128 * h) and h in (12, 48) and x.dtype == torch.float16
    assert scale.shape == (128,) and freq.shape == (1, 1, n, 64, 2, 2)
    assert scale.dtype == freq.dtype == torch.float32 and form in (0, 1, 2)
    assert all(
        t.device == x.device
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in (x, freq, scale)
    )
    with torch.cuda.device(x.device):
        y = x.new_empty((1, h, n, 128))
        status = dll.project(
            x.data_ptr(),
            scale.data_ptr(),
            freq.data_ptr(),
            y.data_ptr(),
            n,
            h,
            eps,
            form,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError("norm_rope failure " + str(status))
        return y


def apply_gate(out, g):
    assert (
        out.shape == g.shape and out.numel() % 4 == 0 and out.data_ptr() != g.data_ptr()
    )
    assert all(
        t.dtype == torch.float16
        and t.device == g.device
        and t.is_cuda
        and t.is_contiguous()
        and t.data_ptr() % 8 == 0
        for t in (out, g)
    )
    with torch.cuda.device(out.device):
        status = dll.gated(
            g.data_ptr(),
            out.data_ptr(),
            out.numel() // 4,
            torch.cuda.current_stream().cuda_stream,
        )
        if status:
            raise RuntimeError("gate failure " + str(status))
    return out
