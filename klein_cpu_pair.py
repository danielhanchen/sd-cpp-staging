"""klein_cpu_pair.py HEAD_DIFF OUT : FLUX.3 klein Q4_K_M on the CPU, our new sd.cpp release against upstream's own Windows CPU download (addada67). Standard library only.
One server run per side (ours, then upstream), 3 images each, 512 px, 4 steps, 8 threads at most, below-normal priority, one thread per P-core on a 13900. Stops itself after LIMIT_MIN (10). Uses models already in the Hugging Face cache; downloads only the two CPU zips."""
import base64, ctypes, hashlib, json, os, re, statistics as S, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
diff, O = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace"), Path(sys.argv[2]).resolve(); O.mkdir(parents=True, exist_ok=True)
STEPS, PX, N = (int(os.environ.get(k, d)) for k, d in (("STEPS", 4), ("PX", 512), ("IMAGES", 3))); T0 = time.time(); END = T0 + 60 * float(os.environ.get("LIMIT_MIN", 10))
m = re.search(r'^\+\s*"(sd-(master-[\w-]+?)-bin-win-cpu-x64\.zip)": "([0-9a-f]{64})"', diff, re.M)
if not m: sys.exit("Z VOID: head.diff names no new Windows CPU build")
SRC = {"ours": (f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{m[2]}/{m[1]}", m[3]),
       "upstream": ("https://github.com/leejet/stable-diffusion.cpp/releases/download/master-1288-addada6/sd-master-addada6-bin-win-cpu-x64.zip", "1b4df16a19a3ad21e327b58f4ef087cde297f7928835be262f0dde601d6bc1f9")}
ps = lambda c: subprocess.run(["powershell", "-NoProfile", "-c", c], capture_output=True, text=True).stdout.strip()
cpu = ps("(Get-CimInstance Win32_Processor).Name"); TH = min(8, int(os.environ.get("THREADS", 8))); mask = int(os.environ["MASK"], 0) if os.environ.get("MASK") else 0x5555 if "13900" in cpu else 0
print("Z CPU", cpu, "| threads", TH, "| affinity", hex(mask) if mask else "none", "|", ps("powercfg /getactivescheme"), "| load before", ps("(Get-CimInstance Win32_Processor).LoadPercentage"), "%", flush=True)
hub = [Path(p) for p in (os.environ.get("HF_HUB_CACHE"), os.environ.get("HF_HOME") and os.path.join(os.environ["HF_HOME"], "hub"), Path.home() / ".cache/huggingface/hub") if p]
def find(*c):
    for repo, f in c:
        for h in hub:
            for p in sorted(h.glob(f"models--{repo.replace('/', '--')}/snapshots/*/{f}")): return str(p)
    sys.exit(f"Z VOID: not in the Hugging Face cache: {c}")
dit = find(("unsloth/flux-3-image-klein-base-GGUF", "flux-3-image-klein-base-Q4_K_M.gguf"), ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"))
te, vae = find(("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf")), find(("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")); print("Z MODEL", Path(dit).name, flush=True)
def unpack(a):
    u, sha = SRC[a]; z = O / f"{a}.zip"; urllib.request.urlretrieve(u, z); h = hashlib.sha256(z.read_bytes()).hexdigest()
    if h != sha: sys.exit(f"Z VOID: {a} zip has another checksum {h}")
    zipfile.ZipFile(z).extractall(O / a); return next((O / a).rglob("sd-server.exe"))
def t(pats, x):
    for p in pats:
        v = [float(k[1]) / (1000 if k[2] == "ms" else 1) for k in re.finditer(p, x)]
        if v: return round(sum(v), 2)
R = {}; rec = {"cpu": cpu, "threads": TH, "mask": mask, "src": SRC, "model": Path(dit).name, "runs": []}
def run(a, port):
    exe = unpack(a); L = []; env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "KEY" not in k}
    p = subprocess.Popen([str(exe), "--diffusion-model", dit, "--llm", te, "--vae", vae, "--listen-ip", "127.0.0.1", "--listen-port", str(port), "-v", "--threads", str(TH), "--mmap"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=exe.parent, creationflags=0x4000)   # BELOW_NORMAL_PRIORITY_CLASS
    dog = threading.Timer(max(1, END - time.time()), p.kill); dog.start()
    try:
        if mask:
            k = ctypes.WinDLL("kernel32", use_last_error=True); k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            if not k.SetProcessAffinityMask(int(p._handle), mask): print("Z NOTE affinity refused", ctypes.get_last_error())
        def rd():
            for b in iter(lambda: p.stdout.read1(65536), b""): L.append(b.decode(errors="replace"))
        threading.Thread(target=rd, daemon=True).start(); U = f"http://127.0.0.1:{port}"
        def call(path, body=None): return json.loads(urllib.request.urlopen(urllib.request.Request(U + path, data=json.dumps(body).encode() if body else None, headers={"Content-Type": "application/json"}), timeout=60).read())
        while True:
            if p.poll() is not None: raise RuntimeError("server ended")
            try: call("/v1/models"); break
            except OSError: time.sleep(.2)
        for i in range(N):
            n0 = len("".join(L)); w = time.time()
            j = call("/sdcpp/v1/img_gen", {"prompt": "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "negative_prompt": "", "width": PX, "height": PX, "batch_count": 1, "seed": 42 + i, "output_format": "png", "sample_params": {"sample_steps": STEPS, "sample_method": "euler", "guidance": {"txt_cfg": 1.0}, "flow_shift": 16.0}})
            while True:
                if p.poll() is not None: raise RuntimeError("server ended or time limit")
                s = call(j["poll_url"])
                if s["status"] in ("completed", "failed", "cancelled"): break
                time.sleep(.1)
            w = time.time() - w
            if s["status"] != "completed": raise RuntimeError(json.dumps(s)[:400])
            time.sleep(.3); x = "".join(L)[n0:]; (O / f"{a}_{42 + i}.png").write_bytes(base64.b64decode(s["result"]["images"][0]["b64_json"]))
            smp = t((r"\] sampling completed, taking ([0-9.]+) ?(m?s)", r"\] sample completed in ([0-9.]+) ?(m?s)"), x)
            r = {"arm": a, "image": i, "wall_s": round(w, 2), "s_per_step": round(smp / STEPS, 3) if smp else None, "text_s": t((r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)", r"encode_prompt completed in ([0-9.]+) ?(m?s)"), x), "decode_s": t((r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)", r"vae_decode completed in ([0-9.]+) ?(m?s)"), x)}
            rec["runs"].append(r); R.setdefault(a, []).append(r); print("Z RUN", json.dumps(r), flush=True)
    except Exception as e: print("Z ERR", a, repr(e)[:300], "|", "".join(L)[-600:].replace("\n", " / "), flush=True)
    finally:
        dog.cancel(); p.kill(); p.wait(); time.sleep(.5); x = "".join(L); (O / f"{a}.log").write_text(x, encoding="utf-8")
        print("Z LIB", a, sorted(set(re.findall(r"ggml-cpu-\w+", x))) or "not named in the log", flush=True); rec[a + "_lib"] = sorted(set(re.findall(r"ggml-cpu-\w+", x)))
for i, a in enumerate(("ours", "upstream")): run(a, 18431 + i)
(O / "out.json").write_text(json.dumps(rec, indent=1))
if all(len(R.get(a, [])) == N for a in SRC) and all(r["s_per_step"] for a in R for r in R[a]):
    d = lambda a, k: S.median(r[k] or 0 for r in R[a])  # noqa: E731
    print("Z PAIR one pair, %d images per side | s/step ours %.3f upstream %.3f = %.2fx | whole image %.1f / %.1f s = %.2fx | text %.1f / %.1f | decode %.1f / %.1f" % (N, d("ours", "s_per_step"), d("upstream", "s_per_step"), d("upstream", "s_per_step") / d("ours", "s_per_step"), d("ours", "wall_s"), d("upstream", "wall_s"), d("upstream", "wall_s") / d("ours", "wall_s"), d("ours", "text_s"), d("upstream", "text_s"), d("ours", "decode_s"), d("upstream", "decode_s")))
    print("Z ALLDONE %.1f min" % ((time.time() - T0) / 60))
else: print("Z VOID: not all images were made"); sys.exit(1)
