#!/usr/bin/env python3
"""Text/image -> 3D asset pipeline (Qwen-Image-2.1 + TRELLIS.2 + Blender).

Drives a ComfyUI server you provide (any GPU) with the bundled workflows:

  ref   --subject "..." --pose t|a|object [--count 4]
        Qwen-Image-2.1 reference image(s) in a rigging pose -> ref_<seed>.png
  mesh  --image ref.png [--faces 200000 --tex 2048]
        TRELLIS.2 image -> textured GLB -> <name>_raw.glb
  post  --glb file.glb [--height 1.8 --tris 0]
        Blender: normalise (feet on z=0, centred, scaled), optional decimate,
        stats report, textured + clay preview sheet -> <name>.glb, preview.png, report.json
  all   --subject "..." --pose t
        ref (1 image) -> mesh -> post

Outputs land in <out-dir>/<name>/ (default: ./out under the current directory).

Configuration (environment, overridable by flags):
  COMFY_URL       ComfyUI base URL          (default http://127.0.0.1:8188, flag --server)
  COMFY_DATA_DIR  ComfyUI data dir holding input/ and output/
                  (default: --comfy-data flag, else ./comfyui or ~/ComfyUI if present)
  BLENDER_BIN     Blender executable        (default: `blender` on PATH, flag --blender)

Examples:
  python3 make3d.py --comfy-data ~/ComfyUI ref --subject "an orc warchief in bone armour" --pose t --count 3 --name orc_warchief
  python3 make3d.py mesh --image out/orc_warchief/ref_123.png --name orc_warchief
  python3 make3d.py post --glb out/orc_warchief/orc_warchief_raw.glb --height 1.9
  python3 make3d.py all --subject "a weathered treasure chest with iron bands" --pose object --name chest

Requirements:
  * A running ComfyUI (v0.37.0+) with the models listed in README.md downloaded
    into its models/ folders, and (for the shipped GGUF workflow) ComfyUI-GGUF.
  * Blender on PATH (or --blender) for the `post` stage.
  * Python 3.10+ standard library for the CLI itself; Pillow only for the
    alpha-fraction check in `mesh --mask auto`.

Shared-GPU coordination (optional):
  On a single shared GPU, pass --lock [--need-gb N] to serialise heavy stages
  through gpu_lock.py (VRAM from amdgpu sysfs / rocm-smi / nvidia-smi).
  Exit code 75 = GPU busy for longer than --wait seconds. Off by default:
  a personal workstation does not need it.
"""
import argparse
import contextlib
import json
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import comfy_api  # noqa: E402
import prompts  # noqa: E402

API_DIR = HERE / "workflows" / "api"
BLENDER = os.environ.get("BLENDER_BIN") or shutil.which("blender") or "blender"


def default_comfy_data():
    env = os.environ.get("COMFY_DATA_DIR")
    if env:
        return pathlib.Path(env).expanduser()
    for cand in (pathlib.Path.cwd() / "comfyui", pathlib.Path.home() / "ComfyUI",
                 HERE / "comfyui"):
        if cand.is_dir():
            return cand
    return pathlib.Path.cwd() / "comfyui"


COMFY_DATA = default_comfy_data()
OUT_ROOT = pathlib.Path.cwd() / "out"


def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:n] or "asset"


def fetch(entry, kinds, dest_dir, rename=None):
    got = []
    for nid, kind, fn, sub, typ in comfy_api.output_files(entry):
        if typ != "output" or kind not in kinds:
            continue
        src = COMFY_DATA / "output" / sub / fn
        dst = dest_dir / (rename(fn) if rename else fn)
        if not src.is_file():
            raise SystemExit(
                f"ComfyUI output {src} not found. Point --comfy-data (or $COMFY_DATA_DIR) "
                f"at the data dir that holds input/ and output/ (tried {COMFY_DATA}).")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        got.append(dst)
    return got


LOCK = {"need_gb": 0.0, "wait": 1800, "enabled": False}


def gpu(purpose):
    if not LOCK["enabled"]:
        return contextlib.nullcontext()
    import gpu_lock  # noqa: PLC0415  (optional dependency, only imported with --lock)
    return gpu_lock.hold(need_gb=LOCK["need_gb"], wait=LOCK["wait"], purpose=purpose)


def run_prompt(server, prompt, label):
    t0 = time.time()
    pid = comfy_api.queue(server, prompt)
    print(f"[+] {label}: queued {pid}")
    entry = comfy_api.wait(server, pid)
    print(f"[✓] {label}: done in {time.time() - t0:.0f}s")
    return entry


def cmd_ref(a):
    out = OUT_ROOT / (a.name or slug(a.subject))
    out.mkdir(parents=True, exist_ok=True)
    base = json.loads((API_DIR / "ref_image.api.json").read_text())
    text = prompts.build(a.subject, a.pose, bg=a.bg)
    (out / "ref_prompt.txt").write_text(text + "\n")
    paths = []
    with gpu(f"make3d ref {out.name} x{a.count}"):
        for i in range(a.count):
            seed = a.seed + i if a.seed is not None else random.randrange(2**32)
            p = json.loads(json.dumps(base))
            p["5"]["inputs"]["prompt"] = text
            p["6"]["inputs"].update(width=a.width, height=a.height)
            p["7"]["inputs"].update(seed=seed, steps=a.steps)
            p["9"]["inputs"]["filename_prefix"] = f"trellis2_ref/{out.name}_{seed}"
            entry = run_prompt(a.server, p, f"ref {i + 1}/{a.count} seed={seed}")
            paths += fetch(entry, {"images"}, out, rename=lambda fn, s=seed: f"ref_{s}.png")
    for pth in paths:
        print(f"    {pth}")
    return paths


def alpha_fraction(path):
    """Fraction of fully transparent pixels (0.0 when the image has no alpha)."""
    from PIL import Image
    im = Image.open(path)
    if "A" not in im.getbands():
        return 0.0
    hist = im.getchannel("A").histogram()
    return sum(hist[:8]) / (im.width * im.height)


def cmd_mesh(a, image=None):
    image = pathlib.Path(image or a.image).resolve()
    name = a.name or slug(image.stem)
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    in_dir = COMFY_DATA / "input" / "trellis2"
    in_dir.mkdir(parents=True, exist_ok=True)
    staged = in_dir / f"{name}_{image.name}"
    shutil.copyfile(image, staged)

    mask = a.mask
    if mask == "auto":
        frac = alpha_fraction(image)
        mask = "alpha" if frac >= 0.05 else "birefnet"
        print(f"[i] mask: {mask} ({frac * 100:.0f}% transparent pixels)")
    p = json.loads((API_DIR / "trellis2_image_to_3d.api.json").read_text())
    p["122"]["inputs"]["image"] = f"trellis2/{staged.name}"
    p["248"]["inputs"]["switch"] = mask == "birefnet"       # False: PNG alpha (InvertMask)
    p["186"]["inputs"]["target_face_count"] = a.faces
    p["288"]["inputs"]["value"] = a.tex                      # UV atlas + base colour bake size
    p["224"]["inputs"]["resolution"] = min(a.tex, 2048)      # normal map
    p["94"]["inputs"]["target_resolution"] = a.upsample
    p["322"]["inputs"]["filename_prefix"] = f"3d/trellis2_{name}"
    if a.seed is not None:
        for off, ks in enumerate(("3", "18", "23", "12")):
            p[ks]["inputs"]["seed"] = a.seed + off
    if a.fast:                                               # drop preview-only branches
        for nid in ("247", "4", "262", "261"):
            p.pop(nid, None)
    with gpu(f"make3d mesh {name}"):
        entry = run_prompt(a.server, p, f"TRELLIS.2 {name}")
    glbs = fetch(entry, {"3d", "meshes", "glb", "files", "result"}, out)
    if not glbs:  # unknown output key: take any .glb
        glbs = [x for x in (fetch(entry, {k for _, k, *_ in comfy_api.output_files(entry)}, out))
                if x.suffix == ".glb"]
    if not glbs:
        raise SystemExit(f"no GLB in outputs: {json.dumps(entry.get('outputs'))[:2000]}")
    raw = out / f"{name}_raw.glb"
    shutil.move(glbs[-1], raw)
    print(f"    {raw}")
    return raw


def cmd_post(a, glb=None):
    glb = pathlib.Path(glb or a.glb).resolve()
    name = a.name or re.sub(r"_raw$", "", glb.stem)
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    threads = ["-t", str(a.threads)] if getattr(a, "threads", 0) else []
    cmd = [BLENDER, "-b", *threads, "--factory-startup", "--python-exit-code", "1",
           "-P", str(HERE / "blender_post.py"), "--",
           "--in", str(glb), "--out-dir", str(out), "--name", name,
           "--height", str(a.height), "--tris", str(a.tris), "--res", str(a.res),
           "--samples", str(a.samples)]
    print("[+] blender:", " ".join(cmd[5:7]), "...")
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    log = (out / "blender.log")
    log.write_text(r.stdout + r.stderr)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"blender failed ({r.returncode}); log: {log}")
    print(f"[✓] blender post done in {time.time() - t0:.0f}s")
    report = json.loads((out / "report.json").read_text())
    print(json.dumps(report, indent=1))
    return out


def main():
    global OUT_ROOT, COMFY_DATA
    sys.stdout.reconfigure(line_buffering=True)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default=os.environ.get("COMFY_URL", "http://127.0.0.1:8188"),
                    help="ComfyUI base URL ($COMFY_URL)")
    ap.add_argument("--comfy-data", default=None,
                    help="ComfyUI data dir holding input/ and output/ ($COMFY_DATA_DIR; "
                         "default: ./comfyui or ~/ComfyUI if present)")
    ap.add_argument("--blender", default=None, help="Blender executable ($BLENDER_BIN, default: PATH)")
    ap.add_argument("--lock", action="store_true",
                    help="serialise GPU stages through gpu_lock.py (shared single GPU)")
    ap.add_argument("--need-gb", type=float, default=0.0,
                    help="with --lock: free VRAM (GiB) required before a GPU stage (0 = no gate)")
    ap.add_argument("--wait", type=int, default=1800, help="max seconds to wait for the GPU lock + VRAM")
    ap.add_argument("--out-dir", default=str(OUT_ROOT),
                    help="root for <name>/ result folders (default: ./out)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def ref_args(p):
        p.add_argument("--subject", required=True, help="what to make, e.g. 'an orc warchief in bone armour'")
        p.add_argument("--pose", choices=["t", "a", "object"], default="t")
        p.add_argument("--bg", choices=["alpha", "grey"], default="alpha",
                       help="alpha: RGBA with transparent background (no BiRefNet needed)")
        p.add_argument("--steps", type=int, default=25)
        p.add_argument("--width", type=int, default=1024)
        p.add_argument("--height", type=int, default=1024)

    def mesh_args(p):
        p.add_argument("--faces", type=int, default=200000, help="decimate target before UV unwrap (template: 700000)")
        p.add_argument("--tex", type=int, default=2048, help="texture/atlas size (template: 4096)")
        p.add_argument("--upsample", type=int, default=1536, help="shape upsample voxel resolution (1024-2048)")
        p.add_argument("--mask", choices=["auto", "alpha", "birefnet"], default="auto",
                       help="auto: PNG alpha if >=5%% transparent, else BiRefNet")
        p.add_argument("--fast", action="store_true", help="skip preview-only nodes")

    def post_args(p, target_height=1.8):
        p.add_argument("--height", dest="height", type=float, default=target_height,
                       help="target height in metres (0 = keep)")
        p.add_argument("--tris", type=int, default=0, help="Blender decimate target (0 = keep)")
        p.add_argument("--res", type=int, default=640, help="preview render size per view")
        p.add_argument("--samples", type=int, default=24)
        p.add_argument("--threads", type=int, default=0, help="blender -t N (0 = all cores)")

    p = sub.add_parser("ref"); ref_args(p)
    p.add_argument("--count", type=int, default=4); p.add_argument("--seed", type=int)
    p.add_argument("--name")
    p = sub.add_parser("mesh"); p.add_argument("--image", required=True); mesh_args(p)
    p.add_argument("--seed", type=int); p.add_argument("--name")
    p = sub.add_parser("post"); p.add_argument("--glb", required=True); post_args(p)
    p.add_argument("--name")
    p = sub.add_parser("all"); ref_args(p); mesh_args(p)
    p.add_argument("--seed", type=int); p.add_argument("--name")
    p.add_argument("--target-height", type=float, default=1.8)
    p.add_argument("--tris", type=int, default=0); p.add_argument("--res", type=int, default=640)
    p.add_argument("--samples", type=int, default=24)
    p.add_argument("--threads", type=int, default=0, help="blender -t N (0 = all cores)")
    a = ap.parse_args()
    LOCK.update(need_gb=a.need_gb, wait=a.wait, enabled=a.lock)
    OUT_ROOT = pathlib.Path(a.out_dir).expanduser().resolve()
    if a.comfy_data:
        COMFY_DATA = pathlib.Path(a.comfy_data).expanduser().resolve()
    if a.blender:
        globals()["BLENDER"] = a.blender

    t0 = time.time()
    try:
        if a.cmd == "ref":
            cmd_ref(a)
        elif a.cmd == "mesh":
            cmd_mesh(a)
        elif a.cmd == "post":
            cmd_post(a)
        else:
            a.count = 1
            a.name = a.name or slug(a.subject)
            with gpu(f"make3d all {a.name}"):          # one lock hold for ref + mesh
                ref = cmd_ref(a)[0]
                raw = cmd_mesh(a, image=ref)
            a.height = a.target_height if a.pose != "object" else 0
            cmd_post(a, glb=raw)
    except TimeoutError as e:
        print(f"[!] GPU busy, gave up after {a.wait}s: {e}", file=sys.stderr)
        sys.exit(75)  # EX_TEMPFAIL, as in gpu_lock.py
    print(f"[✓] total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
