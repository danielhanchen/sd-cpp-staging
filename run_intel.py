"""Prebuilt arms on one Intel CPU. Dirs: FH / FA = fork + PRs, haswell / alderlake variant; FV = alderlake + patch 0084; UH / UA = upstream.
usage: run_intel.py DIR OUT.json [micro,e2e]"""
import hashlib, json, os, re, subprocess, sys, time, urllib.request
from pathlib import Path
R, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.parent.mkdir(exist_ok=True); what = (sys.argv[3] if len(sys.argv) > 3 else "micro,e2e").split(",")
ci = Path("/proc/cpuinfo").read_text(); vnni = bool(re.search(r"\bavx_vnni\b", ci)); n = len(os.sched_getaffinity(0))
g = {Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip() for c in os.sched_getaffinity(0)}
NT = n if len(g) < n and len(g) <= 4 else len(g)   # what Studio passes
rec = {"cpu": re.search(r"model name\s*:\s*(.*)", ci)[1], "avx_vnni": vnni, "allowed": n, "phys": len(g), "threads": NT, "micro": [], "runs": []}
save = lambda: out.write_text(json.dumps(rec, indent=1))
CL = {a: b for a, b in os.environ.items() if "TOKEN" not in a}
T, P = {"GGML_CPU_TILED_OVER_REPACK": "1"}, {"GGML_CPU_TILED_OVER_REPACK": "0"}
# R = what Intel gets today, T = tiled + pairs (PR 141), O = tiled without pairs, U = upstream (always tiled)
ARMS = {"R": ("FH", P), "T": ("FH", T), "O": ("FH", {**T, "GGML_CPU_AVX2_K_PAIRS": "0"}), "U": ("UH", {"MMB_PLAIN": "1"})}
if vnni: ARMS.update({"Ra": ("FA", P), "V": ("FV", P), "Ta": ("FA", T), "Ua": ("UA", {"MMB_PLAIN": "1"})})
if "micro" in what:
    for t in ("q4_K", "q5_K", "q6_K", "q8_0", "bf16", "f16"):
        for K, N, M in [(3072, 3072, 1100), (3072, 9216, 1100)]:
            for nt in (1, NT) if N == 3072 else (NT,):
                row = {"type": t, "K": K, "N": N, "M": M, "nt": nt}
                for r in range(4):
                    for k in (ARMS if r % 2 == 0 else reversed(ARMS)):
                        d, e = ARMS[k]; d = R / d
                        o = subprocess.run([str(d / "mmbench"), str(nt), "3" if nt == 1 else "5", t, str(K), str(N), str(M if nt > 1 else 256)], env=dict(CL, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, cwd=d)
                        m = re.search(r"best ([0-9.]+) s", o.stdout); b = re.search(r"bits (\w+)", o.stdout); w = re.search(r"weight buffer (\w+)", o.stdout)
                        row.setdefault(k, []).append([float(m[1]) if m else None, b[1] if b else (o.stdout + o.stderr)[-200:], w[1] if w else None])
                rec["micro"].append(row); save()
                print(t, K, N, M, "nt", nt, {k: (round(min(x[0] or 9 for x in row[k]) * 1e3, 1), row[k][0][2], (row[k][0][1] or "")[:6]) for k in ARMS}, flush=True)
if "e2e" in what:
    W = out.parent / "models"; W.mkdir(exist_ok=True); f = []
    for repo, q in [("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")]:
        p = W / q.replace("/", "_"); f.append(str(p))
        if not p.exists(): urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{q}", str(p) + ".part"); os.rename(str(p) + ".part", p)
    def go(k, steps, tag):
        d, e = ARMS[k]; d = R / d; o = out.parent / f"{tag}{k}.png"
        c = [str(d / "sd-cli"), "--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", str(steps), "--sampling-method", "euler", "--flow-shift", "16", "-W", "512", "-H", "512", "-s", "42",
             "--threads", str(NT), "-p", "a red fox sitting in fresh snow at dawn, detailed fur", "-o", str(o), "-v", *([] if k[0] == "U" else ["--mmap"])]
        t = time.time(); r = subprocess.run(c, env=dict(CL, LD_LIBRARY_PATH=str(d), **e), capture_output=True, text=True, errors="replace", cwd=d); w = time.time() - t; y = r.stdout + r.stderr
        def q(*ps):
            for p in ps:
                v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for m in re.finditer(p, y)]
                if v: return round(sum(v), 2)
        z = {"arm": k, "tag": tag, "rc": r.returncode, "wall_s": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"),
             "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"), "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"),
             "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-500:], "variant": re.findall(r"libggml-cpu-\w+", y)[:1], "load": os.getloadavg()[0]}
        rec["runs"].append(z); save(); print(json.dumps(z), flush=True)
    go("R", 1, "w")
    for i, k in enumerate("RTUUTRRTUUTR"): go(k, 4, f"h{i}")
    if vnni:
        for i, k in enumerate(["Ra", "V", "Ta", "Ua", "Ua", "Ta", "V", "Ra"] * 2): go(k, 4, f"v{i}")
rec["done"] = True; save(); print("DONE", rec["cpu"])
