import hashlib, json, os, platform, re, subprocess, sys, time, urllib.request
from pathlib import Path
R, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True); rec = {"cpu": platform.processor(), "n": os.cpu_count(), "runs": []}
try: rec["name"] = subprocess.run(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout.strip()
except Exception as e: rec["name"] = str(e)
M = Path("models"); M.mkdir(exist_ok=True); f = []
for repo, n in [("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")]:
    p = (M / n.replace("/", "_")).resolve(); f.append(str(p)); urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{n}", p)
# R repack (what Windows ships), T tiled + PR 141 kernel, O tiled + old kernel; A / B = alderlake build without / with patch 0084
ARMS = {"R": ("H", {}), "T": ("H", {"GGML_CPU_TILED_OVER_REPACK": "1"}), "O": ("H", {"GGML_CPU_TILED_OVER_REPACK": "1", "GGML_CPU_AVX2_K_PAIRS": "0"}), "A": ("A", {}), "B": ("B", {})}
def go(k, steps, tag):
    d, e = ARMS[k]; d = R / d; o = out.parent / f"{tag}{k}.png"
    c = [str(d / "sd-cli.exe"), "--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", str(steps), "--sampling-method", "euler", "--flow-shift", "16", "-W", "512", "-H", "512", "-s", "42",
         "--threads", str(os.cpu_count()), "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v"]
    t = time.time(); r = subprocess.run(c, env=dict(os.environ, **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; x = r.stdout + r.stderr
    q = lambda p: (lambda m: float(m[1]) if m else None)(re.search(p, x))
    z = {"arm": k, "tag": tag, "rc": r.returncode, "wall_s": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+)"), "vae": q(r"decode_first_stage completed, taking ([0-9.]+)"),
         "png": hashlib.sha256(o.read_bytes()).hexdigest()[:16] if o.exists() else x[-500:], "variant": re.findall(r"ggml-cpu-\w+", x)[:1]}
    rec["runs"].append(z); out.write_text(json.dumps(rec, indent=1)); print(json.dumps(z), flush=True); return r.returncode == 0
go("R", 1, "warm")
vn = go("B", 1, "probe") and "alderlake" in str(rec["runs"][-1]["variant"]); rec["avx_vnni"] = vn
for i, k in enumerate("RTOOTRRTOOTR"): go(k, 3, f"h{i}")
if vn:
    for i, k in enumerate("ABBAABBA"): go(k, 3, f"v{i}")
out.write_text(json.dumps(rec, indent=1)); print("DONE", rec["name"])
