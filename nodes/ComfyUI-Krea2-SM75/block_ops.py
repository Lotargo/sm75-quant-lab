"""CUDA entry points for the verified FP16 Krea 2 block operations."""

import ctypes as ct
import os
from pathlib import Path

import torch

if not __debug__:
    raise RuntimeError("Block kernels require Python assertions")

dll = ct.CDLL(str(Path(__file__).with_name("blocks.dll" if os.name == "nt" else "libblocks_sm75.so")))
p, i = ct.c_void_p, ct.c_int
dll.krea_rmsnorm.argtypes = [p, p, p, i, i, ct.c_float, p]
dll.krea_rms_affine.argtypes = [p, p, p, p, p, i, i, i, ct.c_float, p]
dll.krea_gated_residual.argtypes = [p, p, p, p, i, i, i, p]
dll.krea_rmsnorm.restype = dll.krea_rms_affine.restype = dll.krea_gated_residual.restype = i


def eligible(x):
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype == torch.float16
        and not x.requires_grad
        and x.ndim > 0
        and x.numel() > 0
        and x.shape[-1] in (128, 2560, 6144)
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and x.numel() // x.shape[-1] <= 2147483647
    )


def broadcast(x, value):
    return (
        x.ndim == 3
        and type(value) is torch.Tensor
        and not value.requires_grad
        and value.dtype == x.dtype
        and value.device == x.device
        and value.shape == (x.shape[0], 1, x.shape[-1])
    )


def _check(status):
    if status:
        raise RuntimeError(f"Krea 2 block kernel launch failure {status}")


def _weight(x, weight):
    assert (
        eligible(x)
        and type(weight) is torch.Tensor
        and weight.shape == (x.shape[-1],)
        and weight.dtype == torch.float32
        and weight.device == x.device
    )
    return weight.contiguous()


def rmsnorm(x, weight, eps):
    weight = _weight(x, weight)
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _check(dll.krea_rmsnorm(
            x.data_ptr(), weight.data_ptr(), out.data_ptr(),
            x.numel() // x.shape[-1], x.shape[-1], eps,
            torch.cuda.current_stream(x.device).cuda_stream,
        ))
    return out


def rms_affine(x, weight, scale, shift, eps):
    weight = _weight(x, weight)
    assert broadcast(x, scale) and broadcast(x, shift)
    scale, shift = scale.contiguous(), shift.contiguous()
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _check(dll.krea_rms_affine(
            x.data_ptr(), weight.data_ptr(), scale.data_ptr(), shift.data_ptr(),
            out.data_ptr(), *x.shape, eps,
            torch.cuda.current_stream(x.device).cuda_stream,
        ))
    return out


def gated_residual(x, activation, gate):
    assert (
        eligible(x) and eligible(activation)
        and x.shape == activation.shape and x.device == activation.device
        and broadcast(x, gate)
    )
    gate = gate.contiguous()
    if gate.data_ptr() % 4:
        gate = gate.clone()
    assert gate.data_ptr() % 4 == 0
    with torch.cuda.device(x.device):
        out = torch.empty_like(x)
        _check(dll.krea_gated_residual(
            x.data_ptr(), activation.data_ptr(), gate.data_ptr(), out.data_ptr(),
            *x.shape, torch.cuda.current_stream(x.device).cuda_stream,
        ))
    return out
