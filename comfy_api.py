"""Small stdlib-only ComfyUI helpers: UI-workflow -> API-prompt conversion,
queueing, waiting, and collecting output files.

The UI -> API conversion uses the live server's /object_info so widget values
map onto input names exactly the way the frontend does it:
  * widget inputs (INT/FLOAT/STRING/BOOLEAN/COMBO/COLOR) consume widgets_values
    in schema order (required, then optional);
  * INT/COMBO inputs flagged control_after_generate carry one extra value
    ("fixed"/"randomize") that is skipped;
  * COMBO inputs flagged image_upload carry one extra value ("image") that is
    skipped;
  * COMFY_DYNAMICCOMBO_V3 inputs consume the chosen key, then the chosen
    option's nested widgets, which the API names "<parent>.<child>";
  * a linked input overrides its widget value.
"""
import json
import time
import urllib.parse
import urllib.request

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO", "COLOR"}
DYNAMIC_COMBO = "COMFY_DYNAMICCOMBO_V3"
# Frontend-only nodes (no backend class) and preview-only 3D nodes whose
# LOAD_3D viewport widget has no headless meaning.
SKIP_TYPES = {"Note", "MarkdownNote", "Reroute", "Preview3DAdvanced", "Preview3D"}


def _get(url, timeout=30):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def object_info(base):
    return _get(f"{base}/object_info", timeout=60)


def _is_widget(spec):
    t = spec[0]
    if isinstance(t, list):
        return True
    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if opts.get("forceInput"):
        return False
    return t in WIDGET_TYPES or t == DYNAMIC_COMBO


def _consume(inputs, values, idx, out, prefix=""):
    """Assign widget values for one schema level. Returns the new index."""
    for sec in ("required", "optional"):
        for name, spec in inputs.get(sec, {}).items():
            if not _is_widget(spec):
                continue
            opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
            key = prefix + name
            if idx >= len(values):
                return idx
            val = values[idx]
            idx += 1
            out[key] = val
            if spec[0] == DYNAMIC_COMBO:
                chosen = next((o for o in opts.get("options", []) if o["key"] == val), None)
                if chosen is not None:
                    idx = _consume(chosen.get("inputs", {}), values, idx, out, prefix=key + ".")
                continue
            if opts.get("control_after_generate") or opts.get("image_upload"):
                idx += 1
    return idx


def ui_to_api(workflow, oi):
    nodes = {n["id"]: n for n in workflow["nodes"]}
    links = {l[0]: (l[1], l[2]) for l in workflow["links"]}
    prompt = {}
    for nid, n in nodes.items():
        t = n["type"]
        if t in SKIP_TYPES or n.get("mode", 0) in (2, 4):
            continue
        if t not in oi:
            raise KeyError(f"node {nid}: type {t!r} not known to the server")
        if t == "Save3DAdvanced":
            # Headless replacement: SaveGLB takes the same FILE_3D input.
            src = next(i for i in n["inputs"] if i["name"] == "model_3d")
            s_id, s_slot = links[src["link"]]
            prompt[str(nid)] = {"class_type": "SaveGLB", "inputs": {
                "mesh": [str(s_id), s_slot], "filename_prefix": n["widgets_values"][0]}}
            continue
        inputs = {}
        _consume(oi[t]["input"], n.get("widgets_values") or [], 0, inputs)
        for inp in n.get("inputs", []):
            if inp.get("link") is None:
                continue
            s_id, s_slot = links[inp["link"]]
            if nodes[s_id]["type"] in SKIP_TYPES:
                continue
            inputs[inp["name"]] = [str(s_id), s_slot]
        prompt[str(nid)] = {"class_type": t, "inputs": inputs,
                            "_meta": {"title": n.get("title") or t}}
    return prompt


def queue(base, prompt, client_id="trellis2-cli"):
    body = json.dumps({"prompt": prompt, "client_id": client_id}).encode()
    req = urllib.request.Request(f"{base}/prompt", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())["prompt_id"]
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"/prompt rejected: {e.read().decode(errors='replace')}") from None


def wait(base, prompt_id, timeout=3600, poll=3.0, log=print):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        h = _get(f"{base}/history/{prompt_id}")
        if prompt_id in h:
            entry = h[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error" or not status.get("completed", True):
                msgs = [m for m in status.get("messages", []) if m[0] == "execution_error"]
                raise RuntimeError(f"ComfyUI execution error: {json.dumps(msgs)[:4000]}")
            return entry
        q = _get(f"{base}/queue")
        running = any(item[1] == prompt_id for item in q.get("queue_running", []))
        state = "running" if running else "queued"
        if state != last:
            log(f"    [{time.time() - t0:6.0f}s] {state}")
            last = state
        time.sleep(poll)
    raise TimeoutError(f"prompt {prompt_id} not finished after {timeout}s")


def output_files(entry):
    """Yield (node_id, kind, filename, subfolder, type) for every saved file."""
    for nid, out in entry.get("outputs", {}).items():
        for kind, items in out.items():
            if not isinstance(items, list):
                continue
            for it in items:
                if isinstance(it, dict) and "filename" in it:
                    yield nid, kind, it["filename"], it.get("subfolder", ""), it.get("type", "output")
