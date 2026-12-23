# Optional: AMD gfx906 (MI50 / Radeon Pro VII) fallbacks

Only needed if your ComfyUI runs **ROCm on gfx906**. Everything else can
skip this folder.

`gfx906_fallbacks.py` is a ComfyUI custom node with import side effects
only (it registers no nodes). It fixes two gfx906 gaps in ComfyUI's native
TRELLIS.2 pipeline:

1. **Int8 matmul.** `comfy.model_management.supports_int8_compute()`
   returns True on any ROCm device, so int8 checkpoints
   (`trellis_2_int8_convrot`) take the native `torch._int_mm` path, which
   on ROCm goes through hipBLASLt — and hipBLASLt has no gfx906 kernels
   (`HIPBLAS_STATUS_INVALID_VALUE ... hipblasLtMatmulAlgoGetHeuristic`).
   The node probes `torch._int_mm` once per device; if it fails, int8 is
   reported unsupported and ComfyUI emulates it (dequantise → rocBLAS
   GEMM), the same path it uses on MPS/XPU.
2. **BiRefNet deform_conv2d.** The gfx906 torchvision build registers
   `torchvision::deform_conv2d` for CPU only, so background removal fails
   with "Could not run 'torchvision::deform_conv2d' ... 'CUDA' backend".
   The node runs that op on the CPU (fp32, a few seconds) instead.

Both patches probe the native op first, so they are no-ops on stacks that
support them.

## Install

Copy `gfx906_fallbacks.py` into your ComfyUI's `custom_nodes/` directory
and restart ComfyUI. Verify in the startup log:

```
gfx906 fallbacks loaded (int8 matmul probe, deform_conv2d CPU fallback)
```

If your ComfyUI runs in a container with a persistent data volume, copy
the file into the persistent `custom_nodes/` dir so it survives restarts.
