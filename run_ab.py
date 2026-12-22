#!/usr/bin/env python3
"""ggml CPU alderlake variant with (B) and without (A) the AVX-VNNI Q4_K kernel, prebuilt. ops: output bits + best time.
e2e: FLUX.3 klein Q4_K_M 512 px, 4 steps, mirrored order, PNG hashes. H = haswell variant for context. usage: run_ab.py DIR OUT.json"""
import hashlib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
R, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); rec = {}
def save(): out.write_text(json.dumps(rec, indent=1))
ci = Path("/proc/cpuinfo").read_text(); rec["cpu"] = re.search(r"model name\s*:\s*(.*)", ci)[1]
rec["isa"] = [f for f in ("avx2", "avx_vnni", "avx512f") if re.search(rf"\b{f}\b", ci)]; rec["allowed"] = len(os.sched_getaffinity(0))
g = {Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip() for c in os.sched_getaffinity(0)}
phys = len(g); st = rec["allowed"] if phys < rec["allowed"] and phys <= 4 else phys; rec["phys"] = phys; rec["studio_threads"] = st; save()
assert "avx_vnni" in rec["isa"], "this CPU has no AVX-VNNI"
def env(k): return dict({x: y for x, y in os.environ.items() if "TOKEN" not in x}, LD_LIBRARY_PATH=str(R / k))
ops = rec["ops"] = []
for K, N, M in [(256, 8, 4), (256, 16, 16), (512, 64, 20), (512, 24, 1), (768, 40, 3), (1024, 128, 17), (1280, 64, 63), (3072, 256, 33), (3072, 3072, 1024), (3072, 9216, 1024), (3840, 10240, 1024)]:
    for nt in ((1, 8) if N < 3000 else (8, st)):
        row = {"K": K, "N": N, "M": M, "nt": nt}
        for r in range(4):
            for k in ("ABH" if r % 2 == 0 else "HBA"):
                o = subprocess.run([str(R / k / "mmbench"), str(nt), "7", "q4_K", str(K), str(N), str(M)], env=env(k), capture_output=True, text=True, cwd=R / k)
                m = re.search(r"best ([0-9.]+) s", o.stdout); b = re.search(r"bits (\w+)", o.stdout)
                row.setdefault(k, []).append((float(m[1]) if m else None, b[1] if b else (o.stdout + o.stderr)[-200:]))
        ops.append(row); save()
W = out.parent / "models"; W.mkdir(exist_ok=True); f = []
for repo, n in [("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")]:
    p = W / n.replace("/", "_"); f.append(str(p))
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{n}", str(p) + ".part"); os.rename(str(p) + ".part", p)
e2e = rec["e2e"] = []
for nt, order in ((st, "ABBAABBAABBAH"), (8, "ABBAABBA")):
    for i, k in enumerate(order):
        o = out.parent / f"e_{nt}_{i}{k}.png"
        c = [str(R / k / "sd-cli"), "--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", "4", "--sampling-method", "euler", "--flow-shift", "16", "-W", "512", "-H", "512", "-s", "42",
             "--threads", str(nt), "--mmap", "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v"]
        t0 = time.time(); r = subprocess.run(c, env=env(k), capture_output=True, text=True, cwd=R / k); w = time.time() - t0; x = r.stdout + r.stderr
        q = lambda p: (lambda m: float(m[1]) if m else None)(re.search(p, x))
        e2e.append({"arm": k, "nt": nt, "rc": r.returncode, "wall_s": round(w, 2), "te": q(r"get_learned_condition completed, taking ([0-9.]+)"), "sampling": q(r"\] sampling completed, taking ([0-9.]+)"),
                    "vae": q(r"decode_first_stage completed, taking ([0-9.]+)"), "png": hashlib.sha256(o.read_bytes()).hexdigest()[:16] if o.exists() else x[-600:], "load": os.getloadavg()[0], "variant": re.findall(r"libggml-cpu-\w+", x)[:1]}); save()
rec["done"] = True; save(); print("DONE", out)
