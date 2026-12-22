"""vs_up.py build | run MODEL STEPS | sum : our fork master (+ PR 150) against the newest upstream stable-diffusion.cpp on this CPU. Same compiler, same files, seed, sampler, guidance 1; one resident sd-server per run, two images each (first, later).
O = release-bundle flags, CPU library picked at start, Studio's --mmap.  U = -march=native, --mmap, on AMD also --conv-direct auto,vae=on (its fastest set in the Dec 22 sweeps; all sets were within 3%).
Thread settings: all logical CPUs (order O U U O) and one per physical core (U O O U). env: JOBDIR, OSHA, USHA, LIMIT_MIN."""
import json, os, re, statistics as st, subprocess, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent; what = sys.argv[1]; J = Path(os.environ.setdefault("JOBDIR", os.getcwd())); T0 = time.time()
if what == "run": os.environ["MODEL"] = sys.argv[2]
sys.path.insert(0, str(H)); import job
OSHA, USHA = os.environ.get("OSHA", "6caca5b770aeac2828cd5168b5f1a3633d9a969c"), os.environ.get("USHA", "addada676a2a1f23b49c69ad416185b72b74084d"); CPU = Path("/proc/cpuinfo").read_text(); AMD = "AuthenticAMD" in CPU
fl = [f for f in ("avx2", "avx_vnni", "avx512f", "avx512_vnni", "avx512_bf16", "amx_int8") if re.search(rf"\b{f}\b", CPU)]
if what == "build":
    base = "-G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF"
    job.rec(kind="host", cpu=re.search(r"model name\s*:\s*(.*)", CPU)[1], phys=job.PHYS, allowed=job.ALLOWED, isa=fl, cc=job.sh("${CC:-cc} --version | head -1").strip(), ours=OSHA, upstream=USHA)
    job.sh(f"git clone -q https://github.com/leejet/stable-diffusion.cpp up && cd up && git checkout -q {USHA} && git submodule update --init --recursive --depth 1 ggml thirdparty/cutlass", cwd=J)
    job.sh(f"git clone -q https://github.com/unslothai/stable-diffusion.cpp fk && cd fk && git checkout -q {OSHA} && git submodule update --init --recursive ggml && git submodule update --init --depth 1 thirdparty/cutlass && cp {H}/0084.patch scripts/unsloth/ggml-patches/ && for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done && {sys.executable} {H}/gate.py ggml/src/ggml-cpu/arch/x86/cpu-feats.cpp", cwd=J)
    lib = ["haswell"] + (["alderlake"] if "avx_vnni" in fl else []) + (["icelake"] if "avx512_vnni" in fl else []) + (["zen4"] if "avx512_bf16" in fl else []) + (["sapphirerapids"] if "amx_int8" in fl else [])
    for n, src, f, t in (("U", "up", "-DGGML_NATIVE=ON '-DCMAKE_CXX_FLAGS=-march=native' '-DCMAKE_C_FLAGS=-march=native'", "sd-server"), ("O", "fk", "-DGGML_NATIVE=OFF -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON", "sd-server " + " ".join("ggml-cpu-" + x for x in lib))):
        t0 = time.time(); job.sh(f"cmake -S {src} -B b_{n} {base} {f} && cmake --build b_{n} -j {job.ALLOWED} --target {t}", f"build_{n}.log", cwd=J); job.rec(kind="build", arm=n, s=round(time.time() - t0))
elif what == "run":
    model, steps = sys.argv[2], int(sys.argv[3]); job.need("huggingface_hub"); files = job.fetch(); LIM = float(os.environ.get("LIMIT_MIN", 170)) * 60
    A = {"O": (J / "b_O/bin/sd-server", ["--mmap"]), "U": (J / "b_U/bin/sd-server", ["--mmap"] + (["--conv-direct", "auto,vae=on"] if AMD else []))}
    ZEN4 = AMD and "avx512f" in fl and "avx_vnni" not in fl; full = steps   # X = ours with the AVX-512 library, which patch 0008 keeps Zen 4 from loading (test switch)
    if ZEN4: A["X"] = A["O"]
    for th, n, order in (("all", job.ALLOWED, "OXUUXO" if ZEN4 else "OUUO"), ("core", job.PHYS, "UXOOXU" if ZEN4 else "UOOU")):
        steps = full // 2 if ZEN4 and th == "core" else full
        if th == "core" and n == job.ALLOWED: continue
        for i, a in enumerate(order):
            if time.time() - T0 > LIM: job.rec(kind="skip", model=model, th=th, i=i, arm=a); continue
            try:
                os.environ.pop("GGML_TEST_ZEN4_AVX512", None)
                if a == "X": os.environ["GGML_TEST_ZEN4_AVX512"] = "1"
                s = job.Srv(A[a][0], files, ["--threads", str(n), *A[a][1]], f"{model}_{th}{i}{a}")
                for k, seed in enumerate((42, 43)): job.rec(kind="run", model=model, arm=a, th=th, n=n, rep=i, img=k, ready_s=s.ready_s, **{x: y for x, y in s.gen(512, steps, seed=seed, save=f"{model}_{a}_{seed}").items() if x != "info"})
                v = next((m[0] for _, x in s.lines for m in [re.search(r"libggml-cpu-\w+", x)] if m), None); job.rec(kind="peak", model=model, arm=a, th=th, rep=i, peak_gb=s.stop(), lib=v)
            except Exception: job.rec(kind="run", model=model, arm=a, th=th, rep=i, error=traceback.format_exc()[-1500:])
if what in ("run", "sum"):
    R = [json.loads(x) for x in (job.ART / "results.jsonl").read_text().splitlines()]; ok = [r for r in R if r["kind"] == "run" and "error" not in r]
    for m, th in sorted({(r["model"], r["th"]) for r in ok}):
        for img in (0, 1):
            z = {a: [r for r in ok if (r["model"], r["th"], r["img"], r["arm"]) == (m, th, img, a)] for a in "OUX"}
            if not (z["O"] and z["U"]): continue
            d = lambda a, k: st.median(r[k] or 0 for r in z[a]); print("Z VS", m, th, z["O"][0]["n"], "threads", z["O"][0]["steps"], "steps", ("first" if img == 0 else "later"), "| ours %.1f upstream %.1f s = %.2fx" % (d("O", "wall_s"), d("U", "wall_s"), d("U", "wall_s") / d("O", "wall_s")),
                "| runs", [r["wall_s"] for r in z["O"]], [r["wall_s"] for r in z["U"]], "| s/step %.2f / %.2f, text %.1f / %.1f, decode %.1f / %.1f" % tuple(d(a, k) for k in ("s_per_step", "te_s", "decode_s") for a in "OU"), *(["| ours with AVX-512 %.1f s = %.2fx, runs" % (d("X", "wall_s"), d("U", "wall_s") / d("X", "wall_s")), [r["wall_s"] for r in z["X"]], "s/step %.2f text %.1f decode %.1f" % tuple(d("X", k) for k in ("s_per_step", "te_s", "decode_s"))] if z["X"] else []), flush=True)
        pk = {a: [r["peak_gb"]["rss"] for r in R if r["kind"] == "peak" and (r["model"], r["th"], r["arm"]) == (m, th, a)] for a in "OUX"}; an = {a: [r["peak_gb"]["anon"] for r in R if r["kind"] == "peak" and (r["model"], r["th"], r["arm"]) == (m, th, a)] for a in "OUX"}
        print("Z MEM", m, th, "peak RSS GB ours", pk["O"], "upstream", pk["U"], "AVX-512", pk["X"], "| without file pages", an["O"], an["U"], {r.get("lib") for r in R if r["kind"] == "peak" and r["arm"] == "O"}, flush=True)
    for r in R:
        if "error" in r: print("Z ERR", r.get("model"), r.get("arm"), r["error"][-300:])
