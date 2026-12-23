"""gfx906 (MI50 / Radeon Pro VII) fallbacks for ComfyUI's native TRELLIS.2 pipeline.

Loaded as a custom node (no nodes, import side effects only). Copy this file
into your ComfyUI custom_nodes/ directory and restart ComfyUI (see README.md
in this folder). Optional: only needed on ROCm/gfx906.

1. INT8 matmul. comfy.model_management.supports_int8_compute() returns True on any
   ROCm device, so int8 checkpoints (trellis_2_int8_convrot) take comfy_kitchen's
   native path, torch._int_mm, which on ROCm is hipBLASLt-only. hipBLASLt has no
   gfx906 kernels ("Cannot read TensileLibrary_lazy_gfx906.dat"), so sampling dies
   with HIPBLAS_STATUS_INVALID_VALUE in hipblasLtMatmulAlgoGetHeuristic. The patch
   probes torch._int_mm once per device; if it fails, int8 is reported unsupported
   and ComfyUI emulates it (dequantise -> regular rocBLAS GEMM), the same path it
   uses on MPS/XPU. The failed probe is a clean API error; GEMMs work afterwards.

2. deform_conv2d. The gfx906 torchvision build registers torchvision::deform_conv2d
   for CPU only, so native BiRefNet (RemoveBackground) fails with "Could not run
   'torchvision::deform_conv2d' with arguments from the 'CUDA' backend". BiRefNet
   only uses it in the decoder's ASPPDeformable blocks; running that op on the CPU
   (fp32) costs a few seconds. birefnet.py looks the name up at call time, so
   rebinding the module attribute is enough. The native op is tried first, so both
   patches become no-ops on a stack that supports them.
"""
import logging

import torch
import torchvision.ops

log = logging.getLogger("gfx906_fallbacks")

# ------------------------------------------------------------------ 1. int8 matmul
_int8_probe = {}


def _int_mm_works(device):
    key = str(device)
    if key not in _int8_probe:
        try:
            a = torch.ones(32, 32, dtype=torch.int8, device=device)
            torch._int_mm(a, a)
            torch.cuda.synchronize(device)
            _int8_probe[key] = True
        except Exception as e:  # HIPBLAS_STATUS_INVALID_VALUE on gfx906
            _int8_probe[key] = False
            log.warning("gfx906 fallback: torch._int_mm unavailable on %s (%s); "
                        "int8 checkpoints will use emulated (dequantised) matmul",
                        key, str(e).splitlines()[0][:120])
    return _int8_probe[key]


def _patch_int8():
    import comfy.model_management as mm
    orig = mm.supports_int8_compute

    def supports_int8_compute(device=None):
        if not orig(device):
            return False
        if torch.version.hip is None:
            return True
        dev = device if device is not None else mm.get_torch_device()
        dev = torch.device(dev)
        if dev.type != "cuda":
            return True
        return _int_mm_works(dev)

    mm.supports_int8_compute = supports_int8_compute


# ------------------------------------------------------------------ 2. deform_conv2d
_native_deform = torchvision.ops.deform_conv2d
_deform_cpu = False


def deform_conv2d(input, offset, weight, bias=None, stride=(1, 1), padding=(0, 0),
                  dilation=(1, 1), mask=None):
    global _deform_cpu
    if input.device.type != "cpu" and not _deform_cpu:
        try:
            return _native_deform(input, offset, weight, bias, stride=stride, padding=padding,
                                  dilation=dilation, mask=mask)
        except NotImplementedError as e:
            if "deform_conv2d" not in str(e):
                raise
            _deform_cpu = True
            log.warning("gfx906 fallback: torchvision deform_conv2d has no GPU kernel, using CPU")
    if input.device.type == "cpu":
        return _native_deform(input, offset, weight, bias, stride=stride, padding=padding,
                              dilation=dilation, mask=mask)
    dev, dt = input.device, input.dtype
    cpu = lambda t: None if t is None else t.detach().to("cpu", torch.float32)  # noqa: E731
    out = _native_deform(cpu(input), cpu(offset), cpu(weight), cpu(bias), stride=stride,
                         padding=padding, dilation=dilation, mask=cpu(mask))
    return out.to(dev, dt)


def _patch_deform():
    torchvision.ops.deform_conv2d = deform_conv2d
    try:
        import comfy.background_removal.birefnet as birefnet
        birefnet.deform_conv2d = deform_conv2d
    except ImportError:
        pass


_patch_int8()
_patch_deform()
log.warning("gfx906 fallbacks loaded (int8 matmul probe, deform_conv2d CPU fallback)")

NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
