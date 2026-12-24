"""Opt-in model clone for tested WAN configurations. No global forward replacement."""

import logging

import torch

log = logging.getLogger("WAN.SM75")
SHAPES = {(24, 5400): 129, (40, 14688): 128}


def make_override(grouped):
    from comfy.ldm.modules import attention

    state = {"checked": set(), "rejected": set(), "calls": 0}

    def override(func, q, k, v, heads, **kwargs):
        def stock():
            return func(q, k, v, heads, **kwargs)

        opts = kwargs.get("transformer_options", {})
        if (
            func is not attention.attention_pytorch.__wrapped__
            or set(kwargs) - {"transformer_options", "_inside_attn_wrapper"}
            or q.ndim != 3
            or q.shape[0] != 1
            or q.shape[-1] != heads * 128
            or q.shape != k.shape
            or q.shape != v.shape
            or opts.get("block_type") != "double"
            or opts.get("patches")
            or opts.get("patches_replace")
            or torch.compiler.is_compiling()
            or not torch.is_inference_mode_enabled()
            or not torch.backends.cuda.mem_efficient_sdp_enabled()
        ):
            return stock()
        tile = SHAPES.get((heads, q.shape[1]))
        key = (q.device, heads, q.shape[1], type(q), type(k), type(v))
        if (
            not tile
            or key in state["rejected"]
            or not all(
                # GGUF text conditioning can propagate its subclass onto FP16 activations.
                # Require the declared shape to match the actual storage layout.
                (
                    type(x) is torch.Tensor
                    or (
                        isinstance(x, torch.Tensor)
                        and type(x).__name__ == "GGMLTensor"
                        and getattr(x, "tensor_type", None) is None
                        and not getattr(x, "patches", None)
                    )
                )
                and x.size() == x.shape
                and x.layout == torch.strided
                and x.is_cuda
                and x.device == q.device
                and x.dtype == torch.float16
                and x.is_contiguous()
                and x.data_ptr() % 16 == 0
                for x in (q, k, v)
            )
            or torch.cuda.get_device_capability(q.device) != (7, 5)
            or torch.cuda.is_current_stream_capturing()
        ):
            return stock()
        try:
            out = grouped(q, k, v, heads, tile)
            if key not in state["checked"]:
                ref = stock()
                if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
                    state["rejected"].add(key)
                    log.warning("[WAN-SM75] mismatch at %s, retaining PyTorch", key)
                    return ref
                state["checked"].add(key)
                log.info("[WAN-SM75] bitwise check passed %s", key)
        except torch.cuda.OutOfMemoryError:
            state["rejected"].add(key)
            log.warning("[WAN-SM75] out of memory at %s, retaining PyTorch", key)
            out = None
        if out is None:
            return stock()
        state["calls"] += 1
        if state["calls"] % (30 if heads == 24 else 40) == 0:
            log.info("[WAN-SM75] accelerated=%d heads=%d", state["calls"], heads)
        return out

    return override


class WanExact:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "model_patches/wan"
    DESCRIPTION = "Opt-in exact SM75 self-attention for WAN 5B 5400 tokens or A14B 14688 tokens. Other inputs keep the original backend."

    def apply(self, model):
        from comfy.ldm.modules import attention
        from comfy.ldm.wan import model as wan

        net = model.get_model_object("diffusion_model")
        opts = model.model_options.get("transformer_options", {})
        if (
            not __debug__
            or str(torch.__version__) != "2.13.0+cu130"
            or not torch.cuda.is_available()
            or torch.cuda.get_device_capability() != (7, 5)
            or type(net) is not wan.WanModel
            or (net.num_heads, net.dim, len(net.blocks))
            not in ((24, 3072, 30), (40, 5120, 40))
            or "optimized_attention_override" in opts
            or wan.optimized_attention is not attention.attention_pytorch
            or any(
                block.self_attn.comfy_attention.function is not None
                or block.cross_attn.comfy_attention.function is not None
                for block in net.blocks
            )
        ):
            log.warning(
                "[WAN-SM75] incompatible configuration, leaving model unchanged"
            )
            return (model,)
        from .kernels import grouped

        clone = model.clone()
        clone.model_options["transformer_options"]["optimized_attention_override"] = (
            make_override(grouped)
        )
        return (clone,)


NODE_CLASS_MAPPINGS = {"WanExactSM75": WanExact}
NODE_DISPLAY_NAME_MAPPINGS = {
    "WanExactSM75": "WAN 2.2 Exact Attention (SM75, experimental)"
}
