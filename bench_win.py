"""bench_win.py KIT OUT [ops|renders|both] : AVX-VNNI port (0084) and packed F16 kernel (0088) on Windows. KIT/A = Alder Lake CPU library today + 0088, KIT/B = the same plus 0084.
ops: Q4_K operator, output bits A against B and best time. renders: 512 px, all logical CPUs and one thread per core. env MODELS = folder with models already there (searched recursively), ROUNDS (3), THREADS (all,core)."""
import hashlib, json, os, re, statistics as S, subprocess, sys, time, urllib.request
from pathlib import Path
K, O = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); what = sys.argv[3] if len(sys.argv) > 3 else "both"; O.mkdir(parents=True, exist_ok=True); NT = os.name == "nt"; X = ".exe" if NT else ""
ps = lambda c: subprocess.run(["powershell", "-NoProfile", "-c", c], capture_output=True, text=True).stdout.strip()
cpu = ps("(Get-CimInstance Win32_Processor).Name"); cores = int(ps("(Get-CimInstance Win32_Processor | Measure-Object -Sum NumberOfCores).Sum")); TH = {"all": os.cpu_count(), "core": cores}
rec = {"cpu": cpu, "id": os.environ.get("PROCESSOR_IDENTIFIER"), "threads": TH, "power": ps("powercfg /getactivescheme"), "ops": [], "runs": []}; print("Z CPU", cpu, rec["id"], TH, rec["power"], flush=True)
save = lambda: (O / "out.json").write_text(json.dumps(rec, indent=1))
def sh(d, a, e=None): return subprocess.run([str(x) for x in a], env=dict({k: v for k, v in os.environ.items() if "TOKEN" not in k}, **(e or {})), capture_output=True, text=True, errors="replace", cwd=d)
if what in ("ops", "both"):
    bad = n = 0; ta = tb = 0.0
    for k, N, M in [(256, 8, 4), (256, 8, 1), (256, 16, 16), (512, 64, 20), (512, 24, 1), (768, 40, 3), (1024, 128, 17), (1280, 64, 63), (3072, 256, 33), (3072, 3072, 256), (3840, 5120, 256)]:
        for nt in (1, TH["all"]):
            row = {"K": k, "N": N, "M": M, "nt": nt}
            for r in range(3):
                for a in ("AB" if r % 2 == 0 else "BA"):
                    p = sh(K / a, [K / a / ("mmbench" + X), nt, 5, "q4_K", k, N, M], {"GGML_CPU_TILED_OVER_REPACK": "0"}); t = p.stdout + p.stderr; b, m = re.search(r"bits (\w+)", t), re.search(r"best ([0-9.]+) s", t)
                    if not b or "weight buffer CPU_REPACK" not in t: print("Z VOID operator test did not run in arm", a, "(no AVX-VNNI here?)", p.returncode, t[-400:]); rec["void"] = t[-400:]; save(); sys.exit(0 if what == "ops" else 1)
                    row.setdefault(a, []).append((float(m[1]), b[1]))
            A, B = min(x[0] for x in row["A"]), min(x[0] for x in row["B"]); same = len({x[1] for q in "AB" for x in row[q]}) == 1; n += 1; bad += not same; ta += A; tb += B; rec["ops"].append(row); save()
            print("Z OP", k, N, M, "threads", nt, "today %.3f ms port %.3f ms %.2fx" % (A * 1e3, B * 1e3, A / B if B else 0), "same bits" if same else "BITS DIFFER", flush=True)
    print("Z BITS %d of %d cases identical; sum of best times today %.1f ms, port %.1f ms" % (n - bad, n, ta * 1e3, tb * 1e3), flush=True)
    if bad: sys.exit(1)
if what == "ops": print("Z ALLDONE"); sys.exit()
MD = O / "models"; MD.mkdir(exist_ok=True); have = os.environ.get("MODELS")
def get(repo, n):
    f = Path(n).name; alt = n.replace("/", "_")
    for d in ([Path(have)] if have else []) + [MD]:
        for p in d.rglob("*"):
            if p.name in (f, alt) and not p.name.endswith(".part"): return str(p)
    p = MD / alt; print("get", n, flush=True); urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/main/{n}", str(p) + ".part"); os.replace(str(p) + ".part", p); return str(p)
p0, p1, r0, r1 = {"GGML_CPU_F16_PACKED": "0"}, {"GGML_CPU_F16_PACKED": "1"}, {"GGML_CPU_TILED_OVER_REPACK": "0"}, {"GGML_CPU_TILED_OVER_REPACK": "1"}
ARMS = {"sd15": {"old": ("A", p0), "packed": ("A", p1)}, "klein": {"old_repack": ("A", {**p0, **r0}), "packed_repack": ("A", {**p1, **r0}), "packed_repack_vnni": ("B", {**p1, **r0}), "packed_tiled": ("A", {**p1, **r1})}}
if os.environ.get("ARMS"): ARMS = {m: {a: v for a, v in d.items() if a in os.environ["ARMS"].split(",")} for m, d in ARMS.items()}; ARMS = {m: d for m, d in ARMS.items() if d}
KG = "unsloth/flux-3-image-klein-GGUF"; M = {}
if "sd15" in ARMS: M["sd15"] = ["-m", get("Comfy-Org/stable-diffusion-v1-5-archive", "v1-5-pruned-emaonly-fp16.safetensors"), "--type", "f16", "--cfg-scale", "1", "--steps", "4"]
if "klein" in ARMS: M["klein"] = ["--diffusion-model", get(KG, "flux-3-image-klein-Q4_K_M.gguf"), "--llm", get("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), "--vae", get("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), "--cfg-scale", "1", "--steps", "3", "--flow-shift", "16", "--mmap"]
def go(m, a, th, tag):
    d, e = ARMS[m][a]; d = K / d; o = O / f"{m}_{a}.png"; o.unlink(missing_ok=True); t = time.time()
    r = sh(d, [d / ("sd-cli" + X), *M[m], "--sampling-method", "euler", "-W", 512, "-H", 512, "-s", 42, "--rng", "cpu", "--threads", TH[th], "-p", "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "-o", o, "-v"], e); w = time.time() - t; y = r.stdout + r.stderr
    def q(p):
        v = [float(x[1]) / (1000 if x[2] == "ms" else 1) for x in re.finditer(p, y)]; return round(sum(v), 2) if v else None
    z = {"m": m, "arm": a, "th": th, "n": TH[th], "tag": tag, "rc": r.returncode, "wall": round(w, 2), "sampling": q(r"\] sampling completed, taking ([0-9.]+) ?(m?s)"), "vae": q(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)"), "te": q(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)"), "lib": re.findall(r"ggml-cpu-\w+", y)[:1], "png": hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else y[-500:]}
    if tag != "warm": rec["runs"].append(z)
    save(); print("Z", json.dumps(z), flush=True); return r.returncode == 0
for m in ARMS:
    if not go(m, list(ARMS[m])[0], "all", "warm"): sys.exit("first render failed")
TT = os.environ.get("THREADS", "all,core").split(",")
for i in range(int(os.environ.get("ROUNDS", 3))):
    J = [(m, a, th) for m in ARMS for th in TT for a in ARMS[m]]
    for m, a, th in (J if i % 2 == 0 else J[::-1]): go(m, a, th, f"r{i}")
for m in ARMS:
    for th in TT:
        for a in ARMS[m]:
            v = [x for x in rec["runs"] if (x["m"], x["arm"], x["th"]) == (m, a, th) and x["rc"] == 0]
            if v: print("Z SUM", m, th, TH[th], a, "n", len(v), "wall %.1f [%.1f-%.1f] sampling %.1f vae %.1f" % (S.median(x["wall"] for x in v), min(x["wall"] for x in v), max(x["wall"] for x in v), S.median(x["sampling"] or 0 for x in v), S.median(x["vae"] or 0 for x in v)), sorted({x["png"] for x in v}), v[0]["lib"], flush=True)
print("Z ALLDONE", flush=True)
