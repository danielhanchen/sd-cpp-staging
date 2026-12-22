"""MiniMax-H3 video decode, 256 x 256, one step, AVX2 library: T = 4x3 tile (master), V = tile off, P = packed kernel. usage: run_h3.py BIN OUT.json MODELDIR"""
import hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request
from pathlib import Path
B, out, MD = (Path(x).resolve() for x in sys.argv[1:4]); out.parent.mkdir(exist_ok=True); MD.mkdir(exist_ok=True, parents=True); D = B.parent / "h43"
if not D.exists(): shutil.copytree(B, D, symlinks=True); [f.unlink() for f in D.glob("libggml-cpu-*.so") if "haswell" not in f.name]
cpu = re.search(r"model name\s*:\s*(.*)", Path("/proc/cpuinfo").read_text())[1]; rec = {"cpu": cpu, "runs": []}
print("Z disk", shutil.disk_usage(MD), flush=True)
def get(n):
    p = MD / n.replace("/", "_")
    if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/unsloth/MiniMax-H3-GGUF/resolve/main/{n}", p)
    return str(p)
F = [get(n) for n in ("minimax_h3_fl2va_pruned-Q2_K.gguf", "vae/minimax_h3_video_vae_fp16.safetensors", "vae/minimax_h3_audio_vae_fp32.safetensors", "qwen3vl_32b_minimax_h3-Q2_K_M.gguf")]
O = {"GGML_CPU_F16_PACKED": "0"}; A = {"T": O, "V": {**O, "GGML_CPU_F16_4X3": "0"}, "P": {}}
def go(k, tag):
    o = out.parent / "h3.avi"; o.unlink(missing_ok=True); t = time.time()
    r = subprocess.run([str(D / "sd-cli"), "-M", "vid_gen", "--diffusion-model", F[0], "--vae", F[1], "--audio-vae", F[2], "--llm", F[3], "--cfg-scale", "1", "--fps", "24", "--video-frames", os.environ.get("H3_FRAMES", "24"), "--sampling-method", "res_multistep", "--scheduler", "simple", "--flow-shift", "12", "--audio-flow-shift", "3",
                        "-p", "a red fox walking through a snowy forest at dawn, the camera slowly tracking it, soft light", "-W", "256", "-H", "256", "--steps", "1", "--seed", "42", "--rng", "cpu", "--flash-attn", "off,diffusion=on,te=auto", "--mmap", "--threads", os.environ.get("H3_THREADS") or str(os.cpu_count()), "-v", "-o", str(o), "--lossless-video"],
                       env=dict({a: b for a, b in os.environ.items() if "TOKEN" not in a}, LD_LIBRARY_PATH=str(D), **A[k]), capture_output=True, text=True, errors="replace", cwd=D); y = r.stdout + r.stderr
    def q(p): v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]; return round(sum(v), 2) if v else None
    z = {"arm": k, "tag": tag, "rc": r.returncode, "wall": round(time.time() - t, 1), "te": q(r"get_learned_condition completed, taking ([\d.]+) ?(m?s)"), "sampling": q(r"\] sampling completed, taking ([\d.]+) ?(m?s)"), "decode": q(r"decode_first_stage completed, taking ([\d.]+) ?(m?s)"), "sha": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-500:]}
    rec["runs"].append(z); print("Z H3", json.dumps(z), flush=True); out.write_text(json.dumps(rec, indent=1)); o.unlink(missing_ok=True)
for i, k in enumerate(os.environ.get("H3_ORDER", "TVPPVT")): go(k, i)
