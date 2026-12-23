#!/usr/bin/env python3
"""Cross-session GPU coordination for a single shared GPU (optional helper).

Useful when several terminals/agents share one card: every heavy job takes
this lock first. The lock is an flock(2) on a fixed file, so it is released
automatically if the holder dies - there are no stale locks. holder.json
says who holds it and why.

On top of the lock, a job states how much VRAM it needs; the job does not
start until the GPU really has that much free. Processes that do not use
the lock (docking servers aside) still show up in the VRAM check. This
tool never stops or kills anything except ComfyUI's own idle model cache
(POST /free on an idle queue).

VRAM is probed from, in order: amdgpu sysfs, `rocm-smi`, `nvidia-smi`.
If none is available the VRAM gate is skipped (the flock still serialises).

CLI:
  gpu_lock.py status
  gpu_lock.py run [--need-gb 14] [--wait 1800] [--purpose TEXT] -- <command ...>

Python:
  import gpu_lock
  with gpu_lock.hold(need_gb=14, purpose="trellis2 dwarf"):
      ...

Environment:
  TRELLIS_GPU_LOCK_DIR   lock dir (default ~/.local/state/qwen-trellis-gpu)
  COMFY_URL              ComfyUI base URL (default http://127.0.0.1:8188)

Exit code 75 (EX_TEMPFAIL) = could not get the lock / VRAM within --wait seconds.
`make3d.py --lock` uses this; without `--lock` nothing here is needed.
"""
import argparse
import contextlib
import datetime
import fcntl
import glob
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

LOCK_DIR = pathlib.Path(os.environ.get(
    "TRELLIS_GPU_LOCK_DIR", pathlib.Path.home() / ".local" / "state" / "qwen-trellis-gpu"))
LOCK_FILE = LOCK_DIR / "gpu.lock"
HOLDER_FILE = LOCK_DIR / "holder.json"
HELD_ENV = "TRELLIS_GPU_LOCK_HELD"          # set for children of a lock holder
COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
GIB = 1024 ** 3
EX_TEMPFAIL = 75


def _log(msg):
    print(f"[gpu-lock] {msg}", file=sys.stderr, flush=True)


# ------------------------------------------------------------------ VRAM
def vram():
    """(used_bytes, total_bytes) of the first GPU, best effort. None if unknown."""
    for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
        try:
            total = int(open(f"{dev}/mem_info_vram_total").read())
            used = int(open(f"{dev}/mem_info_vram_used").read())
            return used, total
        except OSError:
            continue
    # rocm-smi (AMD): "VRAM Total Memory (B): N" / "VRAM Total Used Memory (B): N"
    try:
        out = subprocess.run(["rocm-smi", "--showmeminfo", "vram"],
                             capture_output=True, text=True, timeout=20).stdout
        vals = {}
        for line in out.splitlines():
            if "Total Memory" in line:
                vals["total"] = int(line.rsplit(":", 1)[1])
            elif "Total Used" in line:
                vals["used"] = int(line.rsplit(":", 1)[1])
        if vals.get("total"):
            return vals.get("used", 0), vals["total"]
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    # nvidia-smi (NVIDIA): used,total in MiB
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20).stdout.strip()
        used_mib, total_mib = (x.strip() for x in out.splitlines()[0].split(","))
        return int(used_mib) * 1024 ** 2, int(total_mib) * 1024 ** 2
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        pass
    return None


def free_gib():
    """Free VRAM in GiB, or None when it cannot be measured."""
    got = vram()
    if got is None:
        return None
    used, total = got
    return (total - used) / GIB


def gpu_processes():
    try:
        out = subprocess.run(["rocm-smi", "--showpids"], capture_output=True, text=True, timeout=20).stdout
        rows = [l for l in out.splitlines() if l.strip() and l.strip()[0].isdigit()]
    except (OSError, subprocess.TimeoutExpired):
        rows = []
    try:
        ps = subprocess.run(["docker", "ps", "--format", "{{.Names}}\t{{.Image}}"],
                            capture_output=True, text=True, timeout=20).stdout.splitlines()
        gpu_ctr = []
        for line in ps:
            name = line.split("\t")[0]
            dev = subprocess.run(["docker", "inspect", "-f", "{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}",
                                   name], capture_output=True, text=True, timeout=20).stdout
            if "/dev/kfd" in dev:
                gpu_ctr.append(line)
    except (OSError, subprocess.TimeoutExpired):
        gpu_ctr = []
    return rows, gpu_ctr


# ------------------------------------------------------------------ ComfyUI
def _comfy(path, data=None, timeout=10):
    req = urllib.request.Request(COMFY + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
        return json.loads(body) if body.strip().startswith((b"{", b"[")) else None


def comfy_busy():
    """Number of running+pending ComfyUI prompts, or None if ComfyUI is down."""
    try:
        q = _comfy("/queue")
        return len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
    except Exception:
        return None


def comfy_unload():
    """Ask an idle ComfyUI to drop its cached models (frees its VRAM)."""
    try:
        _comfy("/free", {"unload_models": True, "free_memory": True})
        return True
    except Exception:
        return False


# ------------------------------------------------------------------ lock
def read_holder():
    try:
        h = json.loads(HOLDER_FILE.read_text())
    except (OSError, ValueError):
        return None
    try:
        os.kill(h["pid"], 0)
    except (OSError, KeyError):
        return None  # stale file, holder process is gone (flock is already free)
    return h


_depth = 0


@contextlib.contextmanager
def hold(need_gb=0.0, wait=1800, purpose="", poll=10, unload_comfy=True, release_comfy=True):
    """Take the GPU lock, then (if need_gb > 0) wait until that much VRAM is free.

    Re-entrant within one process, and a no-op in children of a lock holder
    (TRELLIS_GPU_LOCK_HELD=1), so `gpu_lock.py run -- make3d.py ...` does not deadlock.
    """
    global _depth
    if _depth or os.environ.get(HELD_ENV) == "1":
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1
        return

    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOCK_FILE, os.O_RDWR | os.O_CREAT, 0o666)
    deadline = time.time() + wait
    said = None
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            h = read_holder()
            msg = (f"GPU lock held by pid {h['pid']} ({h.get('purpose') or '?'}, since {h.get('since')}, "
                   f"cwd {h.get('cwd')})" if h else "GPU lock held (holder info unavailable)")
            if msg != said:
                _log(msg + f" - waiting up to {int(deadline - time.time())}s")
                said = msg
            if time.time() > deadline:
                os.close(fd)
                raise TimeoutError(msg)
            time.sleep(poll)

    holder = {"pid": os.getpid(), "purpose": purpose, "need_gb": need_gb, "cwd": os.getcwd(),
              "cmd": " ".join(sys.argv), "since": datetime.datetime.now().isoformat(timespec="seconds")}
    HOLDER_FILE.write_text(json.dumps(holder, indent=1))
    try:
        if need_gb and need_gb > 0:
            unloaded = False
            said = None
            while True:
                f = free_gib()
                if f is None:
                    _log("VRAM cannot be measured on this system; skipping the VRAM gate")
                    break
                if f >= need_gb:
                    break
                busy = comfy_busy()
                if unload_comfy and not unloaded and busy == 0:
                    _log(f"{f:.1f} GiB free < {need_gb} GiB; asking idle ComfyUI to unload its cached models")
                    comfy_unload()
                    unloaded = True
                    time.sleep(5)
                    continue
                msg = f"waiting for VRAM: {f:.1f} GiB free, need {need_gb} GiB (ComfyUI queue: {busy})"
                if msg != said:
                    _log(msg)
                    said = msg
                if time.time() > deadline:
                    rows, ctrs = gpu_processes()
                    raise TimeoutError(f"only {f:.1f} GiB VRAM free (need {need_gb}). GPU users: "
                                       f"{rows or '?'}; GPU containers: {ctrs or '?'}")
                time.sleep(poll)
        _log(f"acquired for: {purpose}")
        _depth += 1
        os.environ[HELD_ENV] = "1"
        try:
            yield
        finally:
            _depth -= 1
            os.environ.pop(HELD_ENV, None)
            if release_comfy and comfy_busy() == 0:
                comfy_unload()  # hand the VRAM back to the next user
    finally:
        with contextlib.suppress(OSError):
            if json.loads(HOLDER_FILE.read_text()).get("pid") == os.getpid():
                HOLDER_FILE.unlink()
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)
        _log("released")


# ------------------------------------------------------------------ CLI
def status():
    got = vram()
    if got is None:
        print("VRAM: cannot be measured on this system (no amdgpu sysfs / rocm-smi / nvidia-smi)")
    else:
        used, total = got
        print(f"VRAM: {used / GIB:.2f} / {total / GIB:.2f} GiB used, {(total - used) / GIB:.2f} GiB free")
    h = read_holder()
    rows, ctrs = gpu_processes()
    print("lock:", f"HELD by pid {h['pid']} - {h.get('purpose')} (since {h.get('since')}, cwd {h.get('cwd')})"
          if h else "free")
    print("ComfyUI queue:", comfy_busy())
    print("GPU containers:", *(ctrs or ["none"]), sep="\n  ")
    print("GPU pids (rocm-smi):", *(rows or ["none"]), sep="\n  ")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--need-gb", type=float, default=0.0)
    r.add_argument("--wait", type=int, default=1800)
    r.add_argument("--purpose", default="")
    r.add_argument("command", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    if a.cmd == "status":
        return status()
    cmd = a.command[1:] if a.command[:1] == ["--"] else a.command
    if not cmd:
        ap.error("run: missing command after --")
    try:
        with hold(need_gb=a.need_gb, wait=a.wait, purpose=a.purpose or " ".join(cmd)[:120]):
            sys.exit(subprocess.call(cmd))
    except TimeoutError as e:
        _log(f"gave up: {e}")
        sys.exit(EX_TEMPFAIL)


if __name__ == "__main__":
    main()
