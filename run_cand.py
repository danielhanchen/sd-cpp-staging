"""Whole renders, Q4_K kernel choice. BIN = fork + PRs + 0084 with every CPU library. R = repacked, T = tiled; prefix h = AVX2 library only, else the library the CPU picks by itself. U = upstream AVX2 build, mapped weights."""
import hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
B, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); UP = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None; out.parent.mkdir(exist_ok=True)
ci = Path("/proc/cpuinfo").read_text(); rec = {"cpu": re.search(r"model name\s*:\s*(.*)", ci)[1], "isa": [f for f in ("avx2", "avx_vnni", "avx512f", "avx512_vnni", "amx_int8") if re.search(rf"\b{f}\b", ci)], "n": len(os.sched_getaffinity(0)), "runs": []}; print(rec, flush=True)
MD = Path("models"); MD.mkdir(exist_ok=True)
def get(r, n):
    p = (MD / n.replace("/", "_")).resolve()
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{r}/resolve/main/{n}", p)
    return str(p)
M = {"klein": [("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")],
     "zimage": [("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/FLUX.1-schnell", "ae.safetensors")]}
H = B.parent / "hsw"
if not H.exists():
    shutil.copytree(B, H, symlinks=True)
    for f in H.glob("libggml-cpu-*.so"):
        if f.name != "libggml-cpu-haswell.so": f.unlink()
T, P = {"GGML_CPU_TILED_OVER_REPACK": "1"}, {"GGML_CPU_TILED_OVER_REPACK": "0"}; ARMS = {"R": (B, P), "T": (B, T), "hR": (H, P), "hT": (H, T)}
if UP: ARMS["U"] = (UP, {})
def go(m, k, tag, steps=3):
    d, e = ARMS[k]; f = [get(*x) for x in M[m]]; o = out.parent / "x.png"; o.unlink(missing_ok=True); t = time.time()
    r = subprocess.run([str(d / "sd-cli"), "--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", str(steps), "--sampling-method", "euler", "-W", "512", "-H", "512", "-s", "42", "--threads", str(rec["n"]), "--mmap", "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v",
                        *(["--flow-shift", "16"] if m == "klein" else [])], env=dict({a: b for a, b in os.environ.items() if "TOKEN" not in a}, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; y = r.stdout + r.stderr
    def q(*ps):
        for p in ps:
            v = [float(a[1]) / (1000 if a[2] == "ms" else 1) for a in re.finditer(p, y)]
            if v: return round(sum(v), 2)
    z = {"model": m, "px": 512, "steps": steps, "arm": k, "tag": tag, "rc": r.returncode, "wall_s": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"), "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"),
         "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"), "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-400:], "variant": re.findall(r"libggml-cpu-\w+", y)[:1]}
    if tag != "w": rec["runs"].append(z); out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(z), flush=True)
ORDER = ["R", "T", "hR", "hT", *(["U", "U"] if UP else []), "hT", "hR", "T", "R"] if "avx512f" in rec["isa"] or "avx_vnni" in rec["isa"] else ["R", "T", *(["U"] if UP else []), "T", "R", "R", "T", *(["U"] if UP else []), "T", "R"]
for m in M:
    go(m, "R", "w", 1)
    for i, k in enumerate(ORDER): go(m, k, f"t{i}")
print("DONE", rec["cpu"])
