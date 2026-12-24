import ctypes as ct
import os
from pathlib import Path

import torch

lib = ct.CDLL(str(Path(__file__).with_name("wan.dll" if os.name == "nt" else "libwan_sm75.so")))
ptr = ct.c_void_p
lib.wan.argtypes = [ptr] * 4 + [ct.c_int] * 4 + [ptr]
lib.wan.restype = ct.c_int


def grouped(q, k, v, heads, tile):
    if not __debug__:
        raise RuntimeError("Enable assertion checks")
    n = q.size(1)
    m = k.size(1)
    assert q.shape == (1, n, 128 * heads) and k.shape == v.shape == (1, m, 128 * heads)
    assert heads in (24, 40) and torch.cuda.get_device_capability(q.device) == (7, 5)
    assert all(
        t.device == q.device
        and t.is_cuda
        and t.is_contiguous()
        and t.dtype == torch.float16
        and t.data_ptr() % 16 == 0
        for t in (q, k, v)
    )
    with torch.cuda.device(q.device):
        if tile in (129, 131):
            k = k.view(1, m, heads, 128).transpose(1, 2).contiguous()
        if tile in (130, 131):
            v = v.view(1, m, heads, 128).transpose(1, 2).contiguous()
        out = torch.empty_like(q)
        rc = lib.wan(
            q.data_ptr(),
            k.data_ptr(),
            v.data_ptr(),
            out.data_ptr(),
            n,
            m,
            heads,
            tile,
            torch.cuda.current_stream(q.device).cuda_stream,
        )
        if rc:
            raise RuntimeError(f"WAN CUDA error {rc}")
        return out
