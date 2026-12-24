"""Batch-one Krea 2 GQA. The reference boost is an additive FP16 bias shared by all heads."""

import ctypes as ct
import os
from pathlib import Path

import torch

_lib = ct.CDLL(str(Path(__file__).with_name("grouped.dll" if os.name == "nt" else "libgrouped_sm75.so")))
P = ct.c_void_p
_lib.grouped.argtypes = [P, P, P, P, ct.c_int, P, P, ct.c_int]
_lib.grouped.restype = ct.c_int


def attention(q, k, v, mask):
    n = q.size(2)
    assert q.shape == (1, 48, n, 128) and k.shape == v.shape == (1, 12, n, 128)
    assert 2 <= n <= 16384 and torch.cuda.get_device_capability(q.device) == (7, 5)
    assert all(
        t.device == q.device
        and t.is_cuda
        and t.dtype == torch.float16
        and t.is_contiguous()
        and t.data_ptr() % 16 == 0
        for t in (q, k, v.transpose(1, 2))
    )
    with torch.cuda.device(q.device):
        pitch = 0
        if mask is not None:
            assert (
                mask.shape == (1, 1, n, n)
                and mask.device == q.device
                and mask.dtype == q.dtype
            )
            # The aligned CUTLASS loader can read a complete vector at the row end.
            pitch = (n + 7) // 8 * 8
            if pitch != n:
                mask = torch.nn.functional.pad(mask, (0, pitch - n))
            assert (
                mask.is_contiguous()
                and mask.stride(2) == pitch
                and mask.data_ptr() % 16 == 0
            )
        out = q.new_empty((1, n, 6144))
        status = _lib.grouped(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            n,
            torch.cuda.current_stream(q.device).cuda_stream,
            None if mask is None else mask.data_ptr(),
            pitch,
        )
        if status:
            raise RuntimeError(f"SM75 grouped attention CUDA error {status}")
        return out
