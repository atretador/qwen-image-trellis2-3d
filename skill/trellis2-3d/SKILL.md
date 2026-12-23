---
name: trellis2-3d
description: Generate textured 3D game assets (GLB) from a text description via Qwen-Image-2.1 reference images + TRELLIS.2 image-to-3D in ComfyUI, then normalise/preview in Blender. Use whenever a task asks to create a 3D model, mesh, character, creature, prop, weapon or building from a prompt, or mentions image-to-3D / TRELLIS / "make a GLB". The agent writes a good reference prompt, picks the best reference image, lets TRELLIS.2 build the mesh, then inspects and cleans the result in Blender - it never hand-models organic shapes vertex by vertex.
---

# Text → reference image → TRELLIS.2 mesh → Blender GLB

```
text --Qwen-Image-2.1--> RGBA reference (T/A-pose, transparent background)
     --TRELLIS.2-------> textured GLB (base colour, metallic, roughness, normal, AO)
     --Blender---------> normalised GLB + preview sheet + report.json
```

This skill drives the `qwen-image-trellis2-3d` repo (clone it anywhere; below,
`REPO` = the repo root). It assumes **you** (the user) provide a running
ComfyUI with the models from `REPO/README.md` downloaded - this repo ships
workflows and scripts only, no weights and no server.

## Configuration

| What | Default | Override |
| --- | --- | --- |
| CLI | `python3 REPO/make3d.py` | - |
| ComfyUI URL | `http://127.0.0.1:8188` | `$COMFY_URL` or `--server` |
| ComfyUI data dir (input/output) | `./comfyui` or `~/ComfyUI` if present | `$COMFY_DATA_DIR` or `--comfy-data` |
| Blender | `blender` on PATH | `$BLENDER_BIN` or `--blender` |
| Output dir | `./out` under the current directory | `--out-dir <dir>` → `<dir>/<name>/` |

Results per asset: `ref_<seed>.png`, `<name>_raw.glb`, `<name>.glb`,
`preview.png`, `report.json` (plus `ref_prompt.txt` and `blender.log`).

## Before every GPU run

1. **Tell the user what you are about to run and roughly how long it takes**
   (timings below). Never start a long GPU job silently.
2. **Check first** (no GPU use):
   ```bash
   curl -sf -o /dev/null http://127.0.0.1:8188/ && echo comfy up   # use $COMFY_URL if set
   python3 REPO/gpu_lock.py status   # free VRAM + ComfyUI queue (optional helper)
   blender --version
   ```
   ComfyUI must be v0.37.0+ (first release with native Qwen-Image-2.1 and
   TRELLIS.2 support). If it is down, ask the user to start it - do not
   start/stop servers or kill processes on their machine without asking.
3. **Shared single GPU?** If several people/agents share the card, serialise
   with `make3d.py --lock --need-gb <needed>` (see `REPO/gpu_lock.py`).
   Exit code **75** = gave up waiting. On a personal workstation, skip it.
   Never free VRAM by force (no killing other jobs to make room) - ask.
4. Reference/mesh stages are GPU work; `post` (Blender, Cycles on CPU) is
   not. `make3d.py` prints per-stage times and a total.

Timings below were measured on a 16 GB MI50 (gfx906, ROCm) - expect
different (usually faster on modern NVIDIA) times on other hardware:

| Stage | Time | Peak VRAM | Notes |
| --- | --- | --- | --- |
| Qwen-Image reference, 1024², 25 steps | ~7 min per image | ~14.6 GiB | includes model load; 30 steps ~8 min |
| TRELLIS.2 mesh (defaults) | ~22 min | ~11.8 GiB | output ~192k tris, 2048² textures |
| Blender post (CPU Cycles, 8 views @ 640², 24 spp) | ~15-20 s | - | CPU only |
| `all` end to end | ~29 min | | |

So `ref --count 3` is ~21 min of GPU time before any mesh exists - tell the
user. Lower `--upsample` / `--faces` / `--tex` trade detail for speed/VRAM.

## The loop

### 1. Reference image (decides most of the quality)

```bash
python3 REPO/make3d.py --out-dir <project>/art/3d_gen ref \
    --subject "an orc warchief in bone armour, fur cloak, bare arms" \
    --pose t --count 3 --name orc_warchief
```

- `--pose t` / `a` for anything standing upright; `object` for props,
  weapons, buildings (three-quarter view).
- `--subject` is only the *what*: species, build, clothing, materials,
  colours. Pose, framing, lighting and the transparent background come
  from `REPO/prompts.py` - do not repeat them. Keep held weapons and capes
  that cross the body out of characters you want to rig; make the weapon
  as a separate `object` asset.
- Look at every `ref_<seed>.png` and pick one with: whole body in frame
  with margin, arms and legs clear of the torso, fingers separated, one
  subject, clean alpha. Otherwise regenerate (new seeds) or sharpen the
  subject text - a bad reference never becomes a good mesh.
- References are RGBA: the prompt starts with "This is an RGBA format image
  with transparency." and Qwen-Image-2.1's VAE then decodes a real alpha
  channel, which TRELLIS.2 uses as its mask. `--bg grey` gives an opaque
  plain-grey image instead (then TRELLIS.2 needs BiRefNet for the mask).

### 2. Mesh

```bash
python3 REPO/make3d.py --out-dir <project>/art/3d_gen mesh \
    --image <project>/art/3d_gen/orc_warchief/ref_123.png --name orc_warchief
```

Knobs: `--faces` (decimate target before UV unwrap, default 200000;
template 700000), `--tex` (atlas / base-colour size, default 2048;
template 4096), `--upsample` (shape voxel resolution 1024-2048, default
1536; higher = more detail, VRAM and time), `--seed` (re-roll the 3D
sampling for the same reference), `--fast` (skip preview-only nodes).
`--mask auto` (default) uses the PNG alpha when >= 5% of pixels are
transparent, otherwise BiRefNet - user-supplied photos / concept art
without alpha go the BiRefNet route.

### 3. Post-process and inspect

```bash
python3 REPO/make3d.py --out-dir <project>/art/3d_gen post \
    --glb <project>/art/3d_gen/orc_warchief/orc_warchief_raw.glb --height 1.9
```

- Centres on X/Y, lowest point on Z=0, scales to `--height` metres
  (0 = keep; use 0 for objects), optional `--tris N` Blender decimate
  (keeps UVs/textures).
- **Read `preview.png`**: top row textured, bottom row clay; columns
  front, right, back, three-quarter. Judge geometry on the clay row
  (fused fingers, holes, lumpy back side) and baked-in lighting / smeared
  colour on the textured row.
- **Read `report.json`**: tris/verts, dimensions, `loose_parts`
  (floating fragments), `non_manifold_edges`, `boundary_edges` (holes),
  textures and their sizes. Topology stats are computed on a welded copy -
  glTF splits vertices along UV seams, so an unwelded count would report
  every UV chart as a loose part.
- Then import `<name>.glb` into the project's own asset pipeline.

### One-shot

```bash
python3 REPO/make3d.py --out-dir <project>/art/3d_gen all \
    --subject "..." --pose t --name NAME [--seed S]
```

One reference, then mesh, then post, under one lock hold (with `--lock`).
Use it when the reference does not need picking by eye; otherwise run the
three steps.

## Key facts (do not rediscover these)

- Native ComfyUI TRELLIS.2 is pure PyTorch (sparse conv via a torch hash
  map, mesh post-processing in torch/numpy/scipy), so it runs WITHOUT the
  CUDA-only upstream extensions (o-voxel, CuMesh, nvdiffrast, FlexGEMM).
  Do not install the upstream TRELLIS repo or third-party Trellis2 node
  packs - they need CUDA and are unnecessary here.
- `LoadImage`'s MASK is `1 - alpha`; the workflow inverts it
  (`InvertMask`) before `ImageCropToMask`. `ImageCropToMask.pad_factor`
  must be 1.0 for TRELLIS.2 (1.1 is Pixal3D's value). Keep both if you
  edit the workflow. The shipped workflows come from
  `REPO/build_workflows.py` - regenerate rather than hand-editing them.
- Reference result (`examples/dwarf/`): coherent full 3D dwarf warrior
  matching the reference, invented back side plausible, fingers
  separated; report: 34 loose parts, 101 boundary edges, 1885
  non-manifold edges (small fragments - normal for TRELLIS output; clean
  up in Blender if the asset needs to be watertight).

## Models (bring your own - see README for links)

Qwen-Image-2.1 GGUF Q8_0 diffusion + qwen3vl_8b_int8 text encoder +
bf16 VAE (+ ComfyUI-GGUF), or the official Comfy-Org safetensors builds
on larger-VRAM GPUs (swap the GGUF loader node). TRELLIS.2: int8
diffusion model + shape/texture VAEs + DINOv3 clip vision (+ BiRefNet
only for opaque inputs). MoGe is **not** needed - the Pixal3D branch that
used it was removed when the workflows were built.

## AMD gfx906 (MI50 / Radeon Pro VII) note

If your ComfyUI runs ROCm on gfx906, two gaps need the tiny fallback node
in `REPO/optional/mi50-gfx906/` (int8 matmul emulation - hipBLASLt has no
gfx906 kernels; BiRefNet `deform_conv2d` on CPU). It probes first, so it
is a no-op on stacks that support those ops. Read its README before use.
All other GPUs can ignore it.

## Scope

- Output is a high-poly PBR asset (default ~200k faces before Blender
  decimation). Heavy `--tris` decimation alone does not give a clean
  low-poly stylised look - retopology in Blender is still needed for that.
- No rigging yet: the T/A-pose only makes the mesh rig-ready (Rigify /
  automatic weights in Blender is the natural next step).
