#!/usr/bin/env python3
"""Build/regenerate the TRELLIS.2 workflows from ComfyUI's official template.

Source: `3d_pixal3d_trellis2_image_to_model.json` from the
comfyui_workflow_templates_json package bundled with your ComfyUI install.
That template switches between Pixal3D and TRELLIS.2 with a boolean; this
script removes the Pixal3D/MoGe branch and wires TRELLIS.2 straight through,
then writes:

  workflows/ui/trellis2_image_to_3d.json               (browser, UI format)
  workflows/ui/qwen-image-2.1_3d_ref_{tpose,apose}.json (browser, UI format)
  workflows/api/trellis2_image_to_3d.api.json          (headless, API format)
  workflows/api/ref_image.api.json                     (headless, API format)

The API files are converted from the UI files with the live server's
/object_info, so the two never drift apart. Re-run after a ComfyUI upgrade:

  python3 build_workflows.py --template /path/to/3d_pixal3d_trellis2_image_to_model.json

Finding the template: inside a ComfyUI install it is usually at
`<ComfyUI>/.../comfyui_workflow_templates_json/templates/3d_pixal3d_trellis2_image_to_model.json`
(site-packages or a venv). If --template is omitted this script searches a
few common locations (./ComfyUI, ~/ComfyUI, $COMFY_DATA_DIR, site-packages).

The reference workflows are built from a Qwen-Image-2.1 text-to-image
workflow: pass --base-ref <file.json> (export any Qwen-Image-2.1 GGUF t2i
workflow from your ComfyUI), or omit it to reuse the shipped T-pose workflow
as the base (same node types; only prompt/size/steps/prefix are rewritten).

Node ids below match templates 0.11.66. If a ComfyUI upgrade renumbers
nodes, the script fails loudly - update the id constants to match.
"""
import argparse
import copy
import json
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import comfy_api  # noqa: E402
import prompts  # noqa: E402

UI_DIR = HERE / "workflows" / "ui"
API_DIR = HERE / "workflows" / "api"

# Template node ids (3d_pixal3d_trellis2_image_to_model.json, templates 0.11.66)
PIXAL3D_BRANCH = [319, 298, 55, 56, 242, 314, 315, 318, 316, 317, 313]
T2_COND, T2_UNET = 299, 40
STRUCT_KS, SHAPE_STAGE, TEX_KS = 3, 91, 12
CFG_OVR_A, CFG_OVR_B = 199, 279
LOAD_IMAGE, CROP, SAVE3D, BG_SWITCH = 122, 312, 322, 248
SAVE_PREFIX = "3d/trellis2"

NOTE = """# TRELLIS.2 image -> textured GLB (Qwen-Image -> TRELLIS.2 pipeline)

Derived from ComfyUI's official *Pixal3D / Trellis2 image to model* template with the
Pixal3D/MoGe branch removed (`build_workflows.py` in qwen-image-trellis2-3d).

**Input**: one image of a single object/character. Best: an RGBA PNG with a
transparent background (the `qwen-image-2.1_3d_ref_*` workflows make one - A- or
T-pose front view, spread fingers). The background switch defaults to `false` =
mask from the PNG's alpha (via InvertMask). Set it to `true` for opaque images to
use BiRefNet.

**Pipeline**: structure (32^3 voxels) -> shape 512 -> upsample to 1536 -> shape ->
texture -> remesh (768) -> decimate -> UV unwrap -> bake base colour / metallic /
roughness / normal / AO -> `output/3d/trellis2_*.glb`.

**Knobs**: `DecimateMesh.target_face_count` (template 700k), texture size
(`PrimitiveInt`, 4096), `Trellis2UpsampleStage.target_resolution` (1536; higher =
more detail + VRAM). `ImageCropToMask.pad_factor` is 1.0 as TRELLIS.2 expects
(1.1 is the Pixal3D value).

Headless: `python3 make3d.py mesh --image <png>`.
"""


def find_template(explicit=None):
    """Locate 3d_pixal3d_trellis2_image_to_model.json in a local ComfyUI install."""
    name = "3d_pixal3d_trellis2_image_to_model.json"
    if explicit:
        return pathlib.Path(explicit)
    env = os.environ.get("COMFY_TEMPLATE")
    if env:
        return pathlib.Path(env)
    roots = [x for x in (os.environ.get("COMFY_DATA_DIR"),) if x]
    roots += [str(pathlib.Path.cwd() / "ComfyUI"), str(pathlib.Path.home() / "ComfyUI"),
              str(HERE.parent / "ComfyUI")]
    for root in roots:
        hits = sorted(pathlib.Path(root).rglob(name)) if pathlib.Path(root).is_dir() else []
        if hits:
            return hits[0]
    # site-packages of the current interpreter / common venvs
    try:
        out = subprocess.run([sys.executable, "-c",
                              "import comfyui_workflow_templates_json,pathlib;print(pathlib.Path(comfyui_workflow_templates_json.__file__).parent)"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        if out:
            cand = pathlib.Path(out) / "templates" / name
            if cand.is_file():
                return cand
    except Exception:
        pass
    raise SystemExit(f"template {name} not found. Pass --template <path> (env COMFY_TEMPLATE); "
                     f"searched {roots} and this interpreter's site-packages.")


class Graph:
    def __init__(self, wf):
        self.wf = wf
        self.nodes = {n["id"]: n for n in wf["nodes"]}

    def remove_node(self, nid):
        for l in [l for l in self.wf["links"] if nid in (l[1], l[3])]:
            self.remove_link(l[0])
        self.wf["nodes"] = [n for n in self.wf["nodes"] if n["id"] != nid]
        del self.nodes[nid]

    def remove_link(self, lid):
        link = next(l for l in self.wf["links"] if l[0] == lid)
        _, src, s_slot, dst, d_slot, _ = link
        if src in self.nodes:
            outs = self.nodes[src]["outputs"][s_slot]
            outs["links"] = [x for x in (outs.get("links") or []) if x != lid]
        if dst in self.nodes:
            for inp in self.nodes[dst]["inputs"]:
                if inp.get("link") == lid:
                    inp["link"] = None
        self.wf["links"] = [l for l in self.wf["links"] if l[0] != lid]

    def connect(self, src, out_name, dst, in_name):
        s, d = self.nodes[src], self.nodes[dst]
        s_slot = next(i for i, o in enumerate(s["outputs"]) if o["name"] == out_name)
        d_slot = next(i for i, x in enumerate(d["inputs"]) if x["name"] == in_name)
        if d["inputs"][d_slot].get("link") is not None:
            self.remove_link(d["inputs"][d_slot]["link"])
        lid = self.wf["last_link_id"] = self.wf["last_link_id"] + 1
        typ = s["outputs"][s_slot]["type"]
        self.wf["links"].append([lid, src, s_slot, dst, d_slot, typ])
        s["outputs"][s_slot].setdefault("links", []).append(lid)
        d["inputs"][d_slot]["link"] = lid

    def set_widget(self, nid, idx, value, name=None):
        n = self.nodes[nid]
        n["widgets_values"][idx] = value
        if name and "widgets_values_named" in n:
            n["widgets_values_named"][name] = value

    def add_node(self, typ, pos, inputs, outputs, widgets=()):
        nid = self.wf["last_node_id"] = self.wf["last_node_id"] + 1
        node = {"id": nid, "type": typ, "pos": pos, "size": [220, 60], "flags": {}, "order": 0, "mode": 0,
                "inputs": [{"name": n, "type": t, "link": None} for n, t in inputs],
                "outputs": [{"name": n, "type": t, "links": []} for n, t in outputs],
                "properties": {"Node name for S&R": typ}, "widgets_values": list(widgets)}
        self.wf["nodes"].append(node)
        self.nodes[nid] = node
        return nid

    def add_note(self, text, pos):
        nid = self.wf["last_node_id"] = self.wf["last_node_id"] + 1
        self.wf["nodes"].append({"id": nid, "type": "MarkdownNote", "pos": pos, "size": [760, 620],
                                 "flags": {}, "order": 0, "mode": 0, "inputs": [], "outputs": [],
                                 "properties": {}, "widgets_values": [text]})


def build_trellis2(template):
    wf = copy.deepcopy(template)
    g = Graph(wf)
    for nid in PIXAL3D_BRANCH:
        g.remove_node(nid)
    for dst in (STRUCT_KS, SHAPE_STAGE):
        g.connect(T2_COND, "positive", dst, "positive")
        g.connect(T2_COND, "negative", dst, "negative")
    for dst in (CFG_OVR_A, CFG_OVR_B, TEX_KS):
        g.connect(T2_UNET, "MODEL", dst, "model")
    # Alpha path: LoadImage's MASK is 1 - alpha (1 = transparent). ImageCropToMask wants
    # 1 = subject; its auto-flip heuristic (border vs centre) is unreliable for T-poses,
    # so invert explicitly. Default to the alpha path: BiRefNet is only needed for opaque inputs.
    inv = g.add_node("InvertMask", [-4600, 900], [("mask", "MASK")], [("MASK", "MASK")])
    g.connect(LOAD_IMAGE, "MASK", inv, "mask")
    g.connect(inv, "MASK", BG_SWITCH, "on_false")
    g.set_widget(BG_SWITCH, 0, False, "switch")
    g.set_widget(CROP, 2, 1.0, "pad_factor")              # TRELLIS.2 preprocessing
    g.set_widget(LOAD_IMAGE, 0, "example.png", "image")
    g.set_widget(SAVE3D, 0, SAVE_PREFIX, "filename_prefix")
    wf["groups"] = [gr for gr in wf["groups"] if gr["title"] not in ("Get Camera FoV", "Switch Model Here")]
    g.add_note(NOTE, [-5090, -260])
    wf["id"] = "5e0c2b8e-7f0a-4a39-9d43-trellis2gen"
    return wf


def build_ref(base_ui, pose):
    """Qwen-Image-2.1 1024x1024 workflow with the pose prompt scaffold."""
    wf = copy.deepcopy(base_ui)
    g = Graph(wf)
    subject = "a battle-worn dwarf blacksmith with a braided red beard, leather apron over a wool tunic, heavy boots"
    by_type = {n["type"]: n["id"] for n in wf["nodes"]}
    g.set_widget(by_type["TextEncodeQwenImage21"], 0, prompts.build(subject, pose, bg="alpha"))
    g.set_widget(by_type["EmptyLatentImage"], 0, 1024)
    g.set_widget(by_type["EmptyLatentImage"], 1, 1024)
    ks = by_type["KSampler"]
    g.set_widget(ks, 2, 25)                                # steps
    g.set_widget(by_type["SaveImage"], 0, f"trellis2_ref/{pose}pose")
    note = by_type.get("MarkdownNote")
    if note:
        g.set_widget(note, 0, f"""# Qwen-Image-2.1 -> 3D reference ({pose.upper()}-pose)

Character reference for TRELLIS.2: one front view, {pose.upper()}-pose, fingers
spread, whole body in frame, flat light, RGBA with a transparent background (keep
the "This is an RGBA format image..." wrapper - it makes the VAE decode real alpha,
which TRELLIS.2 then uses as its mask instead of BiRefNet).
Edit only the subject phrase; the rest is the scaffold from `prompts.py`.

Then load the output in `trellis2_image_to_3d`, or headless:
`python3 make3d.py all --subject "..." --pose {pose}`
""")
    return wf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--template", help="path to 3d_pixal3d_trellis2_image_to_model.json "
                                        "(default: search local ComfyUI installs)")
    ap.add_argument("--base-ref", help="Qwen-Image-2.1 t2i workflow JSON to derive the reference "
                                       "workflows from (default: shipped T-pose workflow)")
    ap.add_argument("--ui-dir", default=str(UI_DIR), help="where to write UI workflows")
    ap.add_argument("--server", default=os.environ.get("COMFY_URL", "http://127.0.0.1:8188"))
    args = ap.parse_args()

    ui_dir = pathlib.Path(args.ui_dir)
    oi = comfy_api.object_info(args.server)
    API_DIR.mkdir(parents=True, exist_ok=True)
    ui_dir.mkdir(parents=True, exist_ok=True)

    tpath = find_template(args.template)
    print(f"template: {tpath}")
    t2 = build_trellis2(json.loads(pathlib.Path(tpath).read_text()))
    (ui_dir / "trellis2_image_to_3d.json").write_text(json.dumps(t2, indent=1))
    api = comfy_api.ui_to_api(t2, oi)
    (API_DIR / "trellis2_image_to_3d.api.json").write_text(json.dumps(api, indent=1))
    print(f"trellis2_image_to_3d: {len(t2['nodes'])} UI nodes -> {len(api)} API nodes")

    base_path = (pathlib.Path(args.base_ref) if args.base_ref
                 else ui_dir / "qwen-image-2.1_3d_ref_tpose.json")
    if not base_path.is_file():
        raise SystemExit(f"base ref workflow not found: {base_path}. Pass --base-ref <file.json> "
                         f"(export a Qwen-Image-2.1 t2i workflow from your ComfyUI).")
    base = json.loads(base_path.read_text())
    for pose in ("t", "a"):
        ref = build_ref(base, pose)
        (ui_dir / f"qwen-image-2.1_3d_ref_{pose}pose.json").write_text(json.dumps(ref, indent=1))
    api = comfy_api.ui_to_api(build_ref(base, "t"), oi)
    (API_DIR / "ref_image.api.json").write_text(json.dumps(api, indent=1))
    print(f"ref_image: {len(api)} API nodes")


if __name__ == "__main__":
    main()
