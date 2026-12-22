"""CPU table, Dec 21: sd.cpp against sd.cpp on one CPU VM, resident sd-server in every arm, same files, prompt, seed, sampler.

arms: S = Studio's pinned prebuilt (unsloth fork), Studio's argv;  U = leejet master built here with -march=native in every library
      (and a second build with OpenBLAS for the sweep), its fastest thread count and switches from the sweep;
      F = fork master + open CPU PRs (fprs.diff), built with the release bundle's flags.
env: MODEL=klein|zimage|qwen21|h3image  SMOKE=1 (one prebuilt for every arm, 128 px, no build)
"""
import base64, glob, io, json, os, re, shutil, statistics, subprocess, sys, threading, time, traceback, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
W = Path(os.environ.get("JOBDIR", os.getcwd())); ART = W / "art"; ART.mkdir(parents=True, exist_ok=True)
MODEL = os.environ.get("MODEL", "klein"); SMOKE = os.environ.get("SMOKE") == "1"
UP_SHA = os.environ.get("UP_SHA", "96eeca11"); FORK_SHA = "1cffa3d4"
TAG = "master-982-0518b34-ub8ee94c"
SZIP, SSHA = f"sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64.zip", "018187a189a8105ad390b8b20cda9d958a359d4c7786474008c94c5f366dbc48"
T0 = time.time()
PROMPT = "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo"
PROMPTS = {42: PROMPT, 43: "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light",
           44: "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"}
M = {
    "klein": dict(dit=("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"),
                  te=("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"),
                  vae=("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), shift=16.0, steps=16),
    "zimage": dict(dit=("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), te=("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"),
                   vae=("unsloth/FLUX.1-schnell", "ae.safetensors"), shift=None, steps=8),
    "qwen21": dict(dit=("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"),
                   te=("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"),
                   vae=("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"), shift=None, steps=8),
    "h3image": dict(dit=("unsloth/MiniMax-H3-Image-GGUF", "minimax_h3_image_pruned-Q4_K_M.gguf"),
                    te=("unsloth/MiniMax-H3-GGUF", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
                    vae=("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors"), shift=None, steps=6),
}[MODEL]
if os.environ.get("TE_FILE"): M["te"] = (M["te"][0], os.environ["TE_FILE"])
UMM = ["--mmap"] if os.environ.get("U_MMAP") == "1" else []   # small RAM: upstream maps the files too
REP_STEPS = int(os.environ.get("REP_STEPS", "3")); BIG_STEPS = int(os.environ.get("BIG_STEPS", "2"))
SMALL = 128 if SMOKE else int(os.environ.get("SMALL", "512")); BIG = 192 if SMOKE else int(os.environ.get("BIG", "1024"))
SWEEP_PX = 128 if SMOKE else 256


def log(*a):
    print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)


def rec(**r):
    with open(ART / "results.jsonl", "a") as fh:
        fh.write(json.dumps(r) + "\n")
    log("REC", json.dumps({k: v for k, v in r.items() if k not in ("argv", "lines")})[:900])


def sh(cmd, logname=None, cwd=None):
    p = subprocess.run(["bash", "-c", "set -o pipefail; " + cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=cwd)
    if logname:
        (ART / logname).write_text(p.stdout[-60000:])
    if p.returncode:
        raise RuntimeError(f"rc={p.returncode}: {cmd[:200]}\n{p.stdout[-2500:]}")
    return p.stdout


ALLOWED = len(os.sched_getaffinity(0))


def phys():
    g = set()
    for c in os.sched_getaffinity(0):
        try:
            g.add(Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip())
        except OSError:
            g.add(str(c))
    return len(g)


PHYS = phys()
STUDIO_T = ALLOWED if PHYS < ALLOWED and PHYS <= 4 else PHYS   # Studio's _default_threads on Linux x86


def need(*mods):
    """the job venv ships without these: install what is missing"""
    import importlib, importlib.util
    miss = [m for m in mods if importlib.util.find_spec(m.split(":")[0]) is None]
    if miss:
        pk = " ".join(m.split(":")[-1] for m in miss)
        sh(f"{sys.executable} -m pip install -q {pk} || uv pip install -q --python {sys.executable} {pk} || (pip install -q uv && uv pip install -q --python {sys.executable} {pk})", "pip_need.log")
        importlib.invalidate_caches()


def fetch():
    from huggingface_hub import hf_hub_download
    out = {}
    for k in ("dit", "te", "vae"):
        t = time.time(); out[k] = hf_hub_download(*M[k]); log("got", k, M[k], round(time.time() - t), "s")
    return out


def get_shipped():
    d = W / "S"
    if not d.exists():
        d.mkdir(); z = W / SZIP
        urllib.request.urlretrieve(f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/{SZIP}", z)
        import hashlib
        assert hashlib.sha256(z.read_bytes()).hexdigest() == SSHA, "sha mismatch"
        shutil.unpack_archive(z, d)
    b = next(d.rglob("sd-server")); 
    for f in b.parent.iterdir():
        if f.is_file(): f.chmod(0o755)
    return b


def build_all(variant):
    j = ALLOWED
    base = "-G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF"
    sh("which ninja || (apt-get update -qq && apt-get install -y -qq ninja-build cmake)", "apt.log")
    try:
        sh("apt-get update -qq; apt-get install -y -qq libopenblas-dev pkg-config", "apt2.log")
    except Exception as e:  # noqa: BLE001
        log("no openblas", e)
    if not (W / "up").exists():
        sh(f"git clone -q https://github.com/leejet/stable-diffusion.cpp up && cd up && git checkout -q {UP_SHA} && git submodule update --init --recursive --depth 1 ggml thirdparty/cutlass", cwd=W)
        sh(f"git clone -q https://github.com/unslothai/stable-diffusion.cpp fk && cd fk && git checkout -q {FORK_SHA} && git submodule update --init --recursive ggml && git submodule update --init --depth 1 thirdparty/cutlass"
           f" && git apply {next(p for p in (HERE/'fprs.diff', Path.cwd()/'fprs.diff') if p.exists())} && for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done", cwd=W)
    times = {}

    def b(name, src, flags, targets):
        t = time.time()
        sh(f"cmake -S {src} -B b_{name} {base} {flags} && cmake --build b_{name} -j {j} --target {targets}", f"build_{name}.log", cwd=W)
        times[name] = round(time.time() - t); log("built", name, times[name], "s")
        return W / f"b_{name}/bin/sd-server"
    nat = "-DGGML_NATIVE=ON '-DCMAKE_CXX_FLAGS=-march=native' '-DCMAKE_C_FLAGS=-march=native'"
    out = {"U": b("U", "up", nat, "sd-server")}
    vt = f"ggml-cpu-{variant}" if variant else ""
    out["F"] = b("F", "fk", "-DGGML_NATIVE=OFF -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON"
                 f" -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON", f"sd-server {vt}")
    try:
        out["Ub"] = b("Ub", "up", nat + " -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS", "sd-server")
    except Exception as e:  # noqa: BLE001
        log("BLAS build failed", str(e)[-1500:])
    rec(kind="build", seconds=times)
    return out


class Srv:
    """sd-server with every log line timestamped, peak RSS split into anon / file."""
    port = 18200

    def __init__(self, binp, files, args, name):
        Srv.port += 1; self.port = Srv.port; self.lines = []; self.name = name
        argv = [str(binp), "--diffusion-model", files["dit"], "--llm", files["te"], "--vae", files["vae"], "--listen-ip", "127.0.0.1",
                "--listen-port", str(self.port), "-v", *args]
        self.argv = argv
        env = dict(os.environ, LD_LIBRARY_PATH=f"{Path(binp).parent}:" + os.environ.get("LD_LIBRARY_PATH", ""), OPENBLAS_NUM_THREADS="1")
        env.pop("HF_TOKEN", None)
        self.t0 = time.time()
        self.p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=Path(binp).parent)
        threading.Thread(target=self._read, daemon=True).start()
        self.peak = dict(anon=0, file=0, rss=0); self.run = True
        threading.Thread(target=self._rss, daemon=True).start()
        while True:
            if self.p.poll() is not None:
                time.sleep(.5); raise RuntimeError(f"server died rc={self.p.returncode}: " + "\n".join(x for _, x in self.lines[-25:]))
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5).read(); break
            except Exception:  # noqa: BLE001
                if time.time() - self.t0 > 1200: raise
                time.sleep(.1)
        self.ready_s = round(time.time() - self.t0, 2)

    def _read(self):
        buf = b""
        while True:
            c = os.read(self.p.stdout.fileno(), 65536)
            if not c: break
            buf += c
            parts = re.split(rb"[\r\n]+", buf); buf = parts.pop()
            now = time.time()
            for x in parts:
                if x.strip(): self.lines.append((now, x.decode(errors="replace")))
        (ART / f"srv_{self.name}.log").write_text("\n".join(f"{t-self.t0:.2f} {x}" for t, x in self.lines)[-120000:])

    def _rss(self):
        while self.run:
            try:
                for ln in Path(f"/proc/{self.p.pid}/status").read_text().splitlines():
                    k = {"RssAnon": "anon", "RssFile": "file", "VmRSS": "rss"}.get(ln.split(":")[0])
                    if k: self.peak[k] = max(self.peak[k], int(ln.split()[1]))
            except OSError:
                pass
            time.sleep(.2)

    def call(self, path, body=None):
        r = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode() if body else None,
                                   headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(r, timeout=120).read())

    def gen(self, px, steps, seed=42, batch=1, cfg=1.0, save=None):
        sp = {"sample_steps": steps, "sample_method": "euler", "guidance": {"txt_cfg": cfg}}
        if M["shift"] is not None: sp["flow_shift"] = M["shift"]
        if os.environ.get("SCHED"): sp["scheduler"] = os.environ["SCHED"]
        n0 = len(self.lines); t = time.time()
        j = self.call("/sdcpp/v1/img_gen", {"prompt": PROMPTS.get(seed, PROMPT), "negative_prompt": "", "width": px, "height": px, "batch_count": batch, "seed": seed,
                                            "output_format": "png", "sample_params": sp})
        while True:
            if self.p.poll() is not None: raise RuntimeError("died: " + "\n".join(x for _, x in self.lines[-25:]))
            s = self.call(j["poll_url"])
            if s["status"] in ("completed", "failed", "cancelled"): break
            time.sleep(.1)
        wall = time.time() - t
        if s["status"] != "completed": raise RuntimeError(f"{s['status']}: {json.dumps(s)[:600]}")
        imgs = [i["b64_json"] for i in s["result"]["images"]]
        ln = self.lines[n0:]
        prog = [(tt, int(m[1]), int(m[2])) for tt, x in ln for m in [re.search(r"\|\s*(\d+)/(\d+)\s*-", x)] if m and int(m[2]) == steps]
        first = {}
        for tt, i, n in prog: first.setdefault((i), tt)
        d = [first[i + 1] - first[i] for i in range(1, steps) if i in first and i + 1 in first] if batch == 1 else []
        info = [x[:220] for _, x in ln if re.search(r"completed|taking|conditioning|decode", x) and "[V]" not in x and "DEBUG" not in x][:40]
        def tk(pat):
            v = [float(m[1]) / (1000 if m[2] == "ms" else 1) for _, x in ln for m in [re.search(pat, x)] if m]
            return round(sum(v), 2) if v else None
        # fork wording, then upstream's DGL executor wording
        smp = tk(r"\] sampling completed, taking ([0-9.]+) ?(m?s)") or tk(r"\] sample completed in ([0-9.]+) ?(m?s)")
        te = tk(r"get_learned_condition completed, taking ([0-9.]+) ?(m?s)") or tk(r"encode_prompt completed in ([0-9.]+) ?(m?s)")
        dec = tk(r"decode_first_stage completed, taking ([0-9.]+) ?(m?s)") or tk(r"vae_decode completed in ([0-9.]+) ?(m?s)")
        if save:
            (ART / f"{save}.png").write_bytes(base64.b64decode(imgs[0]))
        return dict(wall_s=round(wall, 2), images=len(imgs), s_per_step=round(smp / steps / len(imgs), 3) if smp else None, sampling_s=smp, te_s=te, decode_s=dec, step_gap_median=round(statistics.median(d), 3) if d else None,
                    px=px, steps=steps, batch=batch, cfg=cfg, info=info)

    def stop(self):
        self.run = False; self.p.terminate()
        try: self.p.wait(30)
        except Exception: self.p.kill()  # noqa: BLE001
        time.sleep(.5)
        return {k: round(v / 2**20, 2) for k, v in self.peak.items()}


def main():
    (ART / "host.txt").write_text(sh("lscpu; free -g; df -h .") + f"\nPHYS={PHYS} ALLOWED={ALLOWED} STUDIO_T={STUDIO_T}\n")
    flags = Path("/proc/cpuinfo").read_text()
    rec(kind="host", cpu=re.search(r"model name\s*:\s*(.*)", flags)[1], phys=PHYS, allowed=ALLOWED,
        isa=[f for f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "avx512_bf16", "amx_int8") if re.search(rf"\b{f}\b", flags)])
    need("huggingface_hub"); S = get_shipped(); hold = {}
    th = threading.Thread(target=lambda: hold.update(fetch())); th.start()
    # the variant the shipped bundle loads here
    v = subprocess.run([str(S.parent / "sd-cli"), "-m", "/nonexistent", "-p", "x", "-v"], capture_output=True, text=True,
                       env=dict(os.environ, LD_LIBRARY_PATH=str(S.parent)), cwd=S.parent)
    m = re.search(r"libggml-cpu-(\w+)\.so", v.stdout + v.stderr); variant = m[1] if m else None
    log("shipped variant", variant, (v.stdout + v.stderr)[-300:] if not m else "")
    bins = {"S": S, "U": S, "F": S, "Ub": S} if SMOKE else {"S": S, **build_all(variant)}
    th.join(); files = hold; assert len(files) == 3, "download failed"
    sh("cat " + " ".join(files.values()) + " > /dev/null")
    st = ["--threads", str(STUDIO_T), "--mmap"]

    # sweep: upstream's thread count, build and switches (one server each, warm-up + 1 timed)
    best = (1e9, "U", ["--threads", str(STUDIO_T), *UMM]); fa_flag = "--attn-type"
    cand = []
    for t in sorted({PHYS, ALLOWED}): cand.append(("U", ["--threads", str(t), *UMM]))
    cand += [*([] if UMM else [("U", None, "--mmap")]), ("U", None, fa_flag, "flash"), ("U", None, fa_flag, "off"), ("U", None, "--conv-direct", "auto,vae=on"), ("Ub", None)]
    for c in cand:
        arm, extra = c[0], (c[1] if c[1] else [*best[2], *c[2:]])
        if SMOKE and fa_flag in extra: continue
        if arm not in bins: continue
        try:
            s = Srv(bins[arm], files, extra, f"sweep_{arm}_{len(extra)}_{'_'.join(extra).replace('/','').replace(',','')[:60]}")
            s.gen(SWEEP_PX, 1); r = s.gen(SWEEP_PX, 3); pk = s.stop()
            rec(kind="sweep", arm=arm, args=extra, peak=pk, **r)
            if r["wall_s"] < best[0] * .98: best = (r["wall_s"], arm, extra)
        except Exception as e:  # noqa: BLE001
            rec(kind="sweep", arm=arm, args=extra, error=str(e)[-800:])
    log("BEST upstream", best); rec(kind="best_upstream", arm=best[1], args=best[2], wall=best[0])
    if MODEL == "zimage":  # Dec 17 sent --cfg-scale 0.0 to upstream: does that run two passes per step?
        s = Srv(bins[best[1]], files, best[2], "cfg0"); s.gen(SWEEP_PX, 1)
        for cfg in (0.0, 1.0): rec(kind="cfgcheck", arm="U", **s.gen(SWEEP_PX, 3, cfg=cfg))
        s.stop()
    A = {"S": (S, st), "U": (bins[best[1]], best[2]), "F": (bins["F"], st)}

    def one(arm, tag, work):
        try:
            s = Srv(*[A[arm][0], files, A[arm][1]], f"{arm}_{tag}")
            for w in work:
                r = s.gen(**w); rec(kind="run", arm=arm, tag=tag, ready_s=s.ready_s, argv=s.argv[-6:], **r)
            pk = s.stop(); rec(kind="peak", arm=arm, tag=tag, px=work[0]["px"], peak_gb=pk)
        except Exception:  # noqa: BLE001
            rec(kind="run", arm=arm, tag=tag, error=traceback.format_exc()[-1500:])
            try: s.stop()
            except Exception: pass  # noqa: BLE001
    for n, arm in enumerate("SUFFUS"):
        w = [dict(px=SMALL, steps=REP_STEPS, save=f"img_{arm}_{SMALL}_r{n//3}"), dict(px=SMALL, steps=REP_STEPS, seed=43)]
        if n < 3 and os.environ.get('NOBATCH') != '1': w.append(dict(px=SMALL, steps=REP_STEPS, seed=44, batch=4))
        one(arm, f"rep{n//3}", w)
    if os.environ.get("BIGRUN", "1") == "1":
        for arm in "SUF": one(arm, "big", [dict(px=BIG, steps=BIG_STEPS, save=f"img_{arm}_{BIG}")])
    if os.environ.get("FULL", "1") == "1":
        for arm in "SUF": one(arm, "full", [dict(px=SMALL, steps=2 if SMOKE else M["steps"], save=f"img_{arm}_{SMALL}_full")])
    try:
        import numpy as np
        from PIL import Image
        for q in sorted(ART.glob("img_[UF]_*.png")):
            r = ART / ("img_S_" + q.name[6:])
            if r.exists():
                m = ((np.asarray(Image.open(q).convert("RGB")).astype(float) - np.asarray(Image.open(r).convert("RGB")).astype(float)) ** 2).mean()
                rec(kind="psnr", img=q.stem, vs="S", psnr=None if m == 0 else round(float(10 * np.log10(65025 / m)), 2))
    except Exception as e:  # noqa: BLE001
        log("psnr failed", e)
    log("DONE")


if __name__ == "__main__":
    main()
