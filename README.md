# Qwen-Image → TRELLIS.2 → GLB

Text → 3D game asset in three steps, driven by ComfyUI workflows plus a
small headless CLI and Blender post-processing:

```
text --Qwen-Image-2.1--> RGBA reference (T/A-pose, transparent background)
     --TRELLIS.2-------> textured GLB (base colour, metallic, roughness, normal, AO)
     --Blender---------> normalised GLB + preview sheet + report.json
```

This repo ships **workflows and scripts only** — no model weights, no
ComfyUI bundle, no containers. Bring your own ComfyUI (any GPU), download
the models below, load the workflows, and either click through in the
browser or drive everything headless with `make3d.py`.

Why this works well: TRELLIS.2 reconstructs what it sees, so the pipeline
starts from a *rigging-pose reference image* (front view, whole body in
frame, fingers spread, flat light) generated as a real RGBA PNG whose
alpha channel becomes TRELLIS.2's mask — no background-removal step
needed. Native ComfyUI TRELLIS.2 is pure PyTorch, so unlike the upstream
TRELLIS repo it needs **no CUDA-only extensions** (o-voxel, CuMesh,
nvdiffrast, FlexGEMM) and runs on ROCm/CPU-friendly stacks too.

![Dwarf reference](examples/dwarf/ref.png) ![Dwarf preview](examples/dwarf/preview.png)

*Example: `examples/dwarf/` — generated reference (left) and the resulting
Blender preview sheet (right: textured row over clay row; front, right,
back, three-quarter). Full prompt and stats in `examples/dwarf/`.*

## Requirements

- **ComfyUI v0.37.0+** (first release with native Qwen-Image-2.1 and
  TRELLIS.2 support), running locally (`http://127.0.0.1:8188` by default).
  Any GPU works — **16 GB VRAM is tested** at the default settings;
  smaller cards need the lower knobs under [Usage](#usage-headless-optional).
- **Blender** on `PATH` (tested: 5.3) for the post stage.
- **Python 3.10+** — the CLI itself is stdlib-only; Pillow is used just
  for the alpha check in `mesh --mask auto` (`pip install pillow`).

## Models (bring your own)

Download into the matching folders of your ComfyUI data dir
(`<ComfyUI>/models/...`). Disk total ≈ 25 GB. VRAM: the tested
configuration runs on a **16 GB** card (measured peaks ≈14.6 GiB for
references, ≈11.8 GiB for meshes — ComfyUI streams weights, so peak VRAM
is well below the on-disk total).

| File | Source (Hugging Face) | Goes in | Size |
| --- | --- | --- | --- |
| `qwen-image-2.1-UC-Q8_0.gguf` | [KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF](https://huggingface.co/KasugaiSakura/Qwen-Image-2.1-Uncensored-Abenzerps-GGUF) | `diffusion_models/` | 7.1 GB |
| `qwen3vl_8b_int8_convrot.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) (`text_encoders/`) | `text_encoders/` | 8.8 GB |
| `qwen_image_2.1_vae_bf16.safetensors` | Comfy-Org/Qwen-Image-2.1 (`vae/`) | `vae/` | 645 MB |
| `trellis_2_int8_convrot.safetensors` | [Comfy-Org/TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) (`diffusion_models/`) | `diffusion_models/` | 4.9 GB |
| `trellis_2_shape_vae_bf16.safetensors` | [Comfy-Org/Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) (`vae/`) | `vae/` | 1.1 GB |
| `trellis_2_texture_vae_bf16.safetensors` | Comfy-Org/Pixal3D (`vae/`) | `vae/` | 905 MB |
| `dino_v3_L_naf_fp32.safetensors` | Comfy-Org/Pixal3D (`clip_vision/`) | `clip_vision/` | 1.2 GB |
| `birefnet.safetensors` *(only for opaque inputs)* | [Comfy-Org/BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) | `background_removal/` | 424 MB |

The shipped reference workflow loads the GGUF diffusion model above via
**[ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF)**
(`custom_nodes/ComfyUI-GGUF`) — install it if you use the GGUF file.
If its loader rejects the file with `Unexpected architecture type
'qwen_image21'`, add `"qwen_image21"` next to `"qwen_image"` in
`IMG_ARCH_LIST` in `custom_nodes/ComfyUI-GGUF/loader.py` (one-line fix;
newer ComfyUI-GGUF may already include it).

**Official safetensors alternative (larger VRAM):** Comfy-Org/Qwen-Image-2.1
also publishes `diffusion_models/qwen_image_2.1_int8_convrot.safetensors`.
To use it, swap the reference workflow's `UnetLoaderGGUF` node for a plain
`UNETLoader` pointing at that file (and drop ComfyUI-GGUF). The GGUF Q8_0
build is what fits in 16 GB alongside everything else.

MoGe is **not** needed: the TRELLIS.2 workflow here is derived from
ComfyUI's official Pixal3D/TRELLIS.2 template with the Pixal3D/MoGe branch
removed (see `build_workflows.py`).

## Workflows

Browser (UI format, in `workflows/ui/` — copy to your ComfyUI workflows
folder or open directly in the frontend):

- `qwen-image-2.1_3d_ref_tpose.json` / `..._apose.json` — Qwen-Image-2.1
  1024² references. Edit only the subject phrase; pose/framing/lighting/
  transparent-background scaffolding lives in `prompts.py`.
- `trellis2_image_to_3d.json` — image → textured GLB. Knobs inside:
  `DecimateMesh.target_face_count`, texture size (`PrimitiveInt`),
  `Trellis2UpsampleStage.target_resolution`. Two details matter and are
  already wired: an explicit `InvertMask` (LoadImage's MASK is
  `1 - alpha`) and `ImageCropToMask.pad_factor = 1.0`.

Headless (API format, in `workflows/api/`): `ref_image.api.json` and
`trellis2_image_to_3d.api.json`, driven by `make3d.py`.

## Usage (headless, optional)

```bash
# 1. Reference image(s) - pick the best ref_<seed>.png by eye
python3 make3d.py --out-dir ./art ref \
    --subject "an orc warchief in bone armour, fur cloak, bare arms" \
    --pose t --count 3 --name orc_warchief

# 2. TRELLIS.2 mesh (RGBA alpha is used as the mask automatically)
python3 make3d.py --out-dir ./art mesh \
    --image ./art/orc_warchief/ref_123.png --name orc_warchief

# 3. Blender normalise + preview + report
python3 make3d.py --out-dir ./art post \
    --glb ./art/orc_warchief/orc_warchief_raw.glb --height 1.9

# ...or all three in one go (one reference, no picking)
python3 make3d.py --out-dir ./art all \
    --subject "a weathered treasure chest with iron bands" --pose object --name chest
```

Each asset lands in `<out-dir>/<name>/`: `ref_<seed>.png`,
`<name>_raw.glb`, `<name>.glb`, `preview.png` (textured + clay views),
`report.json` (tris, dimensions, loose parts, holes), `ref_prompt.txt`.

Useful flags: `--pose t|a|object`, `--bg alpha|grey`, `--seed`,
`--faces` / `--tex` / `--upsample` / `--fast` (mesh size vs speed/VRAM),
`--height` / `--tris` (post), `--server` / `$COMFY_URL`,
`--comfy-data` / `$COMFY_DATA_DIR`, `--blender` / `$BLENDER_BIN`.
Run `python3 make3d.py --help` for the full list.

**VRAM / timings (reference, measured on a 16 GB MI50 gfx906):** a
1024² 25-step reference takes ~7 min (~14.6 GiB peak incl. load); the
default mesh ~22 min (~11.8 GiB peak, ~192k tris, 2048² textures);
Blender post ~15 s CPU. On smaller cards lower `--upsample` (1024),
`--faces` and `--tex`; on larger cards you can raise them towards the
template defaults (1536–2048 / 700k / 4096).

## How it works

- **RGBA trick:** the reference prompt starts with *"This is an RGBA
  format image with transparency."* Qwen-Image-2.1's VAE then decodes a
  real alpha channel, which TRELLIS.2 uses as its mask. `mesh --mask
  auto` checks the alpha fraction (≥5% transparent → alpha path,
  otherwise BiRefNet for opaque inputs like photos/concept art).
- **Prompt scaffold** (`prompts.py`): for characters it enforces T/A-pose,
  spread fingers, front orthographic view, flat shadowless light and
  margin around the figure; for props a three-quarter product view.
  `--subject` is only the *what* (species, build, clothing, materials).
- **TRELLIS.2 graph:** structure → shape → upsample → texture → remesh →
  decimate → UV unwrap → bake base colour / metallic / roughness / normal
  / AO → GLB. Derived from ComfyUI's official template with the
  Pixal3D/MoGe branch removed; regenerate with `build_workflows.py`
  (needs your ComfyUI's template file + a running server) after upgrades.
- **Blender post** (`blender_post.py`): flattens the GLB, centres it,
  puts the lowest point on Z=0, scales to `--height`, optionally
  decimates, then writes the normalised GLB, a preview sheet and
  `report.json` (topology counted on a welded copy — glTF splits
  vertices along UV seams).

## Optional extras

- **Shared single GPU:** `gpu_lock.py` serialises heavy jobs across
  terminals/agents (flock + free-VRAM gate; probes amdgpu sysfs /
  `rocm-smi` / `nvidia-smi`). Use via `make3d.py --lock [--need-gb N]`
  or `gpu_lock.py run -- <command>`. Unnecessary on a personal workstation.
- **AMD gfx906 (MI50 / Radeon Pro VII):** `optional/mi50-gfx906/`
  contains a tiny ComfyUI custom node fixing two ROCm/gfx906 gaps
  (hipBLASLt has no gfx906 int8-matmul kernels; BiRefNet's
  `deform_conv2d` has no GPU kernel). It probes first and is a no-op
  elsewhere. Read its README before use.
- **Agent skill:** `skill/trellis2-3d/SKILL.md` is a portable skill file
  describing the whole loop (prompt craft, picking references, inspecting
  previews/reports) for coding agents. Copy `skill/trellis2-3d/` into
  your agent's skills directory.

## Troubleshooting

- *ComfyUI rejects the workflow / missing nodes:* you need ComfyUI
  v0.37.0+ (native TRELLIS.2 + Qwen-Image-2.1), plus ComfyUI-GGUF for the
  GGUF reference workflow. Regenerate workflows with `build_workflows.py`.
- *GGUF loader: `Unexpected architecture type 'qwen_image21'`*: add
  `"qwen_image21"` to `IMG_ARCH_LIST` in ComfyUI-GGUF's `loader.py`.
- *Mask looks flipped / subject cropped wrong:* keep the shipped
  `InvertMask` node and `ImageCropToMask.pad_factor = 1.0`.
- *Out of VRAM:* lower `--upsample` / `--faces` / `--tex`, generate
  references at 1024², or use the GGUF Q8_0 diffusion model.
- *TRELLIS.2 on gfx906 dies in hipBLASLt / BiRefNet `deform_conv2d`:*
  see `optional/mi50-gfx906/`.
- *`make3d.py` can't find outputs:* set `--comfy-data` (or
  `$COMFY_DATA_DIR`) to the dir holding ComfyUI's `input/` and `output/`.

## Repo layout

```
make3d.py            headless CLI: ref / mesh / post / all
comfy_api.py         stdlib ComfyUI API helpers (queue, wait, UI→API)
prompts.py           reference-image prompt scaffold
blender_post.py      Blender normalise + preview + report
build_workflows.py   regenerate workflows from ComfyUI's template
gpu_lock.py          optional shared-GPU lock + VRAM gate
workflows/ui/        browser workflows (copy into ComfyUI)
workflows/api/       headless API workflows (used by make3d.py)
skill/trellis2-3d/   portable agent skill (SKILL.md)
optional/mi50-gfx906/  ROCm/gfx906 fallbacks (optional)
examples/dwarf/      example reference, preview and report
```

## Credits & license

Scripts and documentation in this repo are MIT licensed (see `LICENSE`).
Model weights and their licenses are theirs: Qwen-Image-2.1 (Qwen),
TRELLIS.2 (Microsoft), ComfyUI and its workflow templates (ComfyUI
contributors), ComfyUI-GGUF (city96), BiRefNet, DINOv3, MoGe. The
TRELLIS.2 workflow JSON is derived from ComfyUI's official
*Pixal3D / Trellis2 image to model* template with the Pixal3D branch
removed — see `build_workflows.py`. Example asset generated with this
pipeline.
