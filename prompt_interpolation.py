"""
Prompt Interpolation nodes for ComfyUI  (single file, no dependencies)

Install: drop this file into  ComfyUI/custom_nodes/  and restart ComfyUI.

Nodes
-----
Prompt Interpolation Batch
    Takes two conditionings (prompt A / prompt B) and builds ONE batched
    conditioning with `frames` entries that blend A -> B. It also expands a
    1-image latent into a `frames`-image latent. Feed both into a normal
    KSampler: one sampling pass produces the whole sequence, and the frame
    count is just a widget on this node.

    With `same_noise` on, every frame starts from the same noise, so only the
    prompt changes between frames (smooth animation).

Image Batch Ping-Pong
    Appends the reversed frames (without repeating the end frames) so the
    animation loops A -> B -> A.
"""
import torch
import torch.nn.functional as F

CURVES = ["linear", "ease_in_out", "ease_in", "ease_out", "smootherstep"]


def _curve(t, name):
    if name == "ease_in_out":
        return t * t * (3.0 - 2.0 * t)
    if name == "ease_in":
        return t * t
    if name == "ease_out":
        return 1.0 - (1.0 - t) ** 2
    if name == "smootherstep":
        return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
    return t


def _pad_tokens(x, length):
    """Zero-pad dim 1 (token axis) of [B, T, D] up to `length` (same as ConditioningAverage)."""
    if x.shape[1] >= length:
        return x
    return F.pad(x, (0, 0, 0, length - x.shape[1]))


class PromptInterpolationBatch:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "conditioning_a": ("CONDITIONING",),
                "conditioning_b": ("CONDITIONING",),
                "latent": ("LATENT", {"tooltip": "Empty latent with batch_size 1"}),
                "frames": ("INT", {"default": 16, "min": 2, "max": 1024, "step": 1}),
                "curve": (CURVES, {"default": "linear"}),
                "t_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "t_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "same_noise": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("conditioning", "latent")
    FUNCTION = "run"
    CATEGORY = "conditioning/interpolation"

    def run(self, conditioning_a, conditioning_b, latent, frames, curve,
            t_start, t_end, same_noise):
        ca, da = conditioning_a[0][0], conditioning_a[0][1]
        cb, db = conditioning_b[0][0], conditioning_b[0][1]

        # interpolation weights: 0 = prompt A ... 1 = prompt B
        t = torch.linspace(t_start, t_end, frames)
        w = _curve(t, curve)

        # --- embeddings -----------------------------------------------------
        ca, cb = ca[:1], cb[:1].to(device=ca.device, dtype=ca.dtype)
        length = max(ca.shape[1], cb.shape[1])
        ca, cb = _pad_tokens(ca, length), _pad_tokens(cb, length)
        wv = w.to(device=ca.device, dtype=ca.dtype).view(-1, 1, 1)
        cond = ca * (1.0 - wv) + cb * wv                      # [frames, T, D]

        extra = dict(da)

        # --- pooled output (SDXL-style models) ------------------------------
        pa, pb = da.get("pooled_output"), db.get("pooled_output")
        if pa is not None and pb is not None:
            pa, pb = pa[:1], pb[:1].to(device=pa.device, dtype=pa.dtype)
            wp = w.to(device=pa.device, dtype=pa.dtype).view(-1, 1)
            extra["pooled_output"] = pa * (1.0 - wp) + pb * wp
        else:
            extra.pop("pooled_output", None)

        # --- attention masks (some Qwen/Lumina-style encoders) --------------
        ma, mb = da.get("attention_mask"), db.get("attention_mask")
        if ma is not None and mb is not None:
            ma, mb = ma[:1], mb[:1].to(ma.device)
            ma = F.pad(ma, (0, length - ma.shape[-1]))
            mb = F.pad(mb, (0, length - mb.shape[-1]))
            union = torch.maximum(ma, mb)
            extra["attention_mask"] = union.expand(frames, *union.shape[1:]).clone()
        else:
            extra.pop("attention_mask", None)

        # --- latent ---------------------------------------------------------
        s = latent["samples"][:1]
        out_latent = {k: v for k, v in latent.items()
                      if k not in ("samples", "batch_index", "noise_mask")}
        out_latent["samples"] = s.repeat(frames, *([1] * (s.ndim - 1)))
        if same_noise:
            # KSampler reads this and generates identical noise for every entry
            out_latent["batch_index"] = [0] * frames

        return ([[cond, extra]], out_latent)


class ImageBatchPingPong:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "enabled": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "image/animation"

    def run(self, images, enabled):
        if not enabled or images.shape[0] < 3:
            return (images,)
        back = torch.flip(images, dims=[0])[1:-1]
        return (torch.cat([images, back], dim=0),)


NODE_CLASS_MAPPINGS = {
    "PromptInterpolationBatch": PromptInterpolationBatch,
    "ImageBatchPingPong": ImageBatchPingPong,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptInterpolationBatch": "Prompt Interpolation Batch",
    "ImageBatchPingPong": "Image Batch Ping-Pong",
}
