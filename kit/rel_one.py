"""rel_one.py OUT WORK TREE REF install|pass N: Unsloth Studio of one git ref, installed WITHOUT PyTorch by its own installer into WORK/TREE, used once like a person does.
Definitions (clean environment, installer, server, processes) come from clean_light.py."""
import collections, hashlib, itertools, json, os, re, subprocess, sys, threading, time
from pathlib import Path
HERE = Path(__file__).resolve().parent; OUTDIR, WORK, TREE, REF, DO, N = sys.argv[1:7]; SERVE = None; (Path(OUTDIR) / TREE).mkdir(parents=True, exist_ok=True)
text = (HERE / "clean_light.py").read_text(encoding="utf-8"); cut = text.index("\nfor d in (HOME, STUDIO, TMP)")
sys.argv = ["clean_light.py", "--ref", REF, "--out", str(Path(OUTDIR) / TREE), "--work", str(Path(WORK) / TREE), "--keep"]; exec(compile(text[:cut], "clean_light.py", "exec"))
LIMIT = time.time() + float(os.environ.get("REL_MIN", "25")) * 60; CAP = float(os.environ.get("REL_MAX_GB", "0.7")) * 1e9; DOWN = [0.0]; FAIL = []


def smi():
    try: r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split("\n")[0].split(",")
    except (OSError, subprocess.TimeoutExpired): return None
    return [int(x) for x in r] if len(r) == 2 else None


ENGINES = ("llama-server", "sd-server", "sd-cli", "audiocpp")
def engines(st):
    r = {}
    for p in family(st.p.pid):
        try: n = os.path.basename(libs(p)[0]).lower()
        except OSError: continue
        if n.startswith(ENGINES): r[p] = n.replace(".exe", "")
    return r


class Peak(threading.Thread):
    def __init__(self): super().__init__(daemon=True); self.top, self.low, self.halt = 0, 1 << 30, False; self.start()
    def run(self):
        while not self.halt:
            m = smi()
            if m: self.top, self.low = max(self.top, m[0]), min(self.low, m[1])
            time.sleep(0.25)
    def end(self): self.halt = True; self.join(25); return self.top, self.low


def cached(repo):
    d = Path(ENV["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots"
    return {str(f.relative_to(s)).replace("\\", "/"): f.stat().st_size for s in (d.iterdir() if d.is_dir() else ()) for f in s.rglob("*") if f.suffix in (".gguf", ".safetensors") and f.exists()}


class Run:
    def __init__(self, tree, boot=False):
        self.tree = tree; self.st = Studio(OUT / f"studio_{tree}_{N}.log"); self.a = self.st.api; t = time.time(); global WORD
        WORD = self.st.ready(WORD); say("SERVER", tree, "ready after", round(time.time() - t, 1), "s")
    def mode(self, m): self.a.ok("PUT", "/api/settings/multi-model", {"mode": m}); say("MODE", self.a.ok("GET", "/api/settings/multi-model"))
    def loaded(self):
        r = {}
        for k, p in (("picture", "/api/inference/images/status"), ("video", "/api/inference/video/status")):
            c, s = self.a.call("GET", p); r[k] = bool(isinstance(s, dict) and s.get("loaded")) if c == 200 else f"HTTP {c}"
        c, s = self.a.call("GET", "/api/inference/status"); r["chat"] = (s.get("active_model") or None) if c == 200 else f"HTTP {c}"
        return r
    def clear(self):
        for p, b in (("/api/inference/images/unload", {}), ("/api/inference/video/unload", {})): self.a.call("POST", p, b, timeout=180)
        m = self.a.call("GET", "/api/inference/status")[1]
        if isinstance(m, dict) and m.get("active_model"): self.a.call("POST", "/api/inference/unload", {"model_path": m["active_model"]}, timeout=180)
        end = time.time() + 30
        while engines(self.st) and time.time() < end: time.sleep(0.5)
        time.sleep(2)
    def load(self, kind, pick, ctx=None):
        """-> (http code, answer). A picture or video load is waited for."""
        if kind == "chat": return self.a.call("POST", "/api/inference/load", {"model_path": pick[0], "gguf_variant": pick[1], "max_seq_length": ctx or 8192}, timeout=600)
        path = {"picture": "images", "video": "video"}[kind]; b = {"model_path": pick[0], "gguf_filename": pick[1], "model_kind": "gguf", **(pick[2] if len(pick) > 2 else {})}
        c, plan = self.a.call("POST", f"/api/inference/{path}/download-plan", b, timeout=300); need = plan.get("total_bytes", 0) if isinstance(plan, dict) else 0
        say("PLAN", kind, pick[:2], round(need / 1e9, 2), "GB", [(e.get("repo_id"), e.get("files")) for e in plan.get("entries", [])] if isinstance(plan, dict) else str(plan)[:300])
        if DOWN[0] + need > CAP: raise RuntimeError(f"not run: {need / 1e9:.1f} GB would have to be downloaded")
        DOWN[0] += need; c, r = self.a.call("POST", f"/api/inference/{path}/load", b, timeout=600)
        if c != 200: return c, r
        def f():
            g = self.a.ok("GET", f"/api/inference/{path}/load-progress")
            if g.get("error"): raise RuntimeError(str(g)[:900])
            return self.a.ok("GET", f"/api/inference/{path}/status")
        poll(f, lambda q: q.get("loaded"), 900, 0.25); return c, r
    def use(self, kind, seed=7, size=int(os.environ.get("R37_SIZE", "1024")), steps=int(os.environ.get("R37_STEPS", "0")) or None):
        """One real use, so that the engine holds what it holds in practice. -> seconds, sha of the pixels' file."""
        t = time.time()
        if kind == "chat":
            m = self.a.ok("GET", "/api/inference/status")["active_model"]
            o = self.a.ok("POST", "/v1/chat/completions", {"model": m, "stream": False, "max_tokens": 32, "temperature": 0, "messages": [{"role": "user", "content": "Reply with one short sentence about sloths."}]})
            return round(time.time() - t, 2), str(o["choices"][0]["message"].get("content"))[:60]
        j = self.a.ok("POST", "/api/inference/images/generate", {"prompt": "a red fox sitting in fresh snow beside a birch tree, photograph", "width": size, "height": size, "seed": seed, **({"steps": steps} if steps else {})}, timeout=600)
        s = round(time.time() - t, 2); im = (j.get("images") or [j])[0]; d = self.a.raw("GET", f"/api/inference/images/gallery/{im['id']}/file")[1]
        n = f"{self.tree}_{kind}_{seed}_{hashlib.sha256(d).hexdigest()[:8]}.png"; (OUT / n).write_bytes(d); return s, n


PROMPTS = ["a red fox sitting in fresh snow beside a birch tree, photograph", "a wooden table with a blue bowl of green apples beside a sunny window, photograph", "an old lighthouse on a rocky coast at dusk, waves, wide photograph", "a small wooden boat on a calm mountain lake in the morning, photograph", "a yellow tram in a narrow street of an old town after rain, photograph"]
CLIP = "a small sailing boat on calm blue water, white clouds, the camera moves slowly closer"


class Day(Run):
    def __init__(self, tree): self.R = {"tree": tree, "pass": N, "steps": {}, "files": {}, "notes": {}}; super().__init__(tree)
    def step(self, name, f):
        r = self.R["steps"]
        if time.time() > LIMIT: r[name] = {"error": "not run: time is up"}; say("STEP", TREE, N, name, r[name]); return
        t = time.time()
        try: x = f() or {}; r[name] = {"s": round(x.pop("s", None) or time.time() - t, 2), **x}
        except Exception as e: r[name] = {"error": f"{type(e).__name__}: {e}"[:900]}; FAIL.append(name)
        say("STEP", TREE, N, name, json.dumps(r[name])[:900]); return not r[name].get("error")
    def lod(self, kind, pick):
        t = time.time(); c, a = self.load(kind, pick); s = time.time() - t
        if c != 200: raise RuntimeError(f"HTTP {c} {str(a)[:600]}")
        q = self.a.call("GET", {"chat": "/api/inference/status", "picture": "/api/inference/images/status", "video": "/api/inference/video/status"}[kind])[1]
        return {"s": s, "evicted": a.get("evicted") if isinstance(a, dict) else None, "card": smi(), **({k: q.get(k) for k in ("engine", "device", "offload_policy", "memory_mode")} if kind != "chat" else {})}
    def pic(self, i, seed):
        t = time.time(); j = self.a.ok("POST", "/api/inference/images/generate", {"prompt": PROMPTS[i], "width": SIZE, "height": SIZE, "seed": seed, **({"steps": STEPS} if STEPS else {})}, timeout=900); s = time.time() - t
        im = (j.get("images") or [j])[0]; d = self.a.raw("GET", f"/api/inference/images/gallery/{im['id']}/file")[1]; n = f"{TREE}_{N}_picture{i + 1}.png"; (OUT.parent / n).write_bytes(d)
        i0, z = 8, b""
        while i0 < len(d): k = int.from_bytes(d[i0:i0 + 4], "big"); z += d[i0 + 8:i0 + 8 + k] if d[i0 + 4:i0 + 8] == b"IDAT" else b""; i0 += k + 12
        return {"s": s, "file": n, "pixels": hashlib.sha256(z).hexdigest()[:12], "bytes": len(d)}
    def ask(self):
        m = self.a.ok("GET", "/api/inference/status")["active_model"]; t = time.time()
        o = self.a.ok("POST", "/v1/chat/completions", {"model": m, "stream": False, "max_tokens": 200, "temperature": 0, "enable_thinking": False, "messages": [{"role": "user", "content": "Explain in five sentences why the sky is blue and why sunsets are red."}]}); s = time.time() - t
        x = str(o["choices"][0]["message"].get("content") or ""); k = (o.get("usage") or {}).get("completion_tokens")
        if len(x) < 80: raise RuntimeError(f"short answer: {x!r}")
        return {"s": s, "tokens": k, "text": x[:160]}
    def clip(self):
        t = time.time(); c, a = self.a.call("POST", "/api/inference/video/generate", {"prompt": CLIP, "seed": 7, "num_frames": 49, **json.loads(os.environ.get("REL_CLIP", "{}"))}, timeout=300)
        if c != 200: raise RuntimeError(f"HTTP {c} {str(a)[:600]}")
        def f(): return self.a.ok("GET", "/api/inference/video/generate-progress")
        g = poll(f, lambda g: not g.get("active") and (g.get("phase") in ("completed", "failed") or g.get("error")), 1800, 0.5); s = time.time() - t
        if s > 720: SLOW.write_text(str(s))
        if g.get("phase") != "completed" or not g.get("video"): raise RuntimeError(str(g)[:700])
        d = self.a.raw("GET", f"/api/inference/video/gallery/{g['video']['id']}/file")[1]; n = f"{TREE}_{N}_clip.mp4"; (OUT.parent / n).write_bytes(d)
        if len(d) < 20000: raise RuntimeError(f"clip of {len(d)} bytes")
        return {"s": s, "file": n, "bytes": len(d)}
    def unload(self, what): self.a.call("POST", f"/api/inference/{what}/unload", {}, timeout=180); time.sleep(3)


SLOW = OUT.parent / "clip_slow.txt"; SIZE = int(os.environ.get("REL_SIZE", "1024")); STEPS = int(os.environ.get("REL_STEPS", "0")) or None; ORDER = ("Q4_K_M", "Q4_K_S", "Q4_0", "Q5_K_M", "Q6_K", "Q8_0", "Q3_K_M", "Q3_K_S", "Q2_K")
VIDEOS = [("unsloth/Wan2.2-TI2V-5B-GGUF", re.compile(r"(?i)^wan2\.2-ti2v-5b-(.+)\.gguf$")), ("unsloth/LTX-2.5-GGUF", re.compile(r"(?i)^(?!.*(connector|audio|vae|upscal)).*ltx-2\.5.*-(Q[^/]+)\.gguf$")), ("unsloth/MiniMax-H3-GGUF", re.compile(r"(?i)^minimax[-_]h3(?!.*qwen).*-(Q[^/]+)\.gguf$"))]
def rank(f): return next((i for i, q in enumerate(ORDER) if f"-{q}." in f), 99)


def picks():
    """Only files that are already on this PC, the same for both versions."""
    g = {}
    for name, repo in (("klein", "unsloth/FLUX.2-klein-4B-GGUF"), ("zimage", "unsloth/Z-Image-Turbo-GGUF"), ("qwen21", "unsloth/Qwen-Image-2.1-GGUF")):
        h = sorted((f for f in cached(repo) if f.endswith(".gguf") and "/" not in f), key=rank)
        if h: g[name] = [repo, h[0]]
    for repo in ("unsloth/Qwen3.5-4B-GGUF", "unsloth/Qwen3.5-2B-GGUF", "unsloth/Qwen3.5-0.8B-GGUF", "unsloth/Qwen3-4B-GGUF"):
        stem = repo.split("/")[1][:-5] + "-"; h = sorted((s, f) for f, s in cached(repo).items() if f.startswith(stem) and f.endswith(".gguf") and s < 6e9)
        if h: g["chat"] = [repo, h[0][1][len(stem):-5]]; break
    g["videos"] = [[repo, min(h, key=rank)] for repo, rx in VIDEOS if (h := [f for f in cached(repo) if rx.search(f.rsplit("/", 1)[-1])])]
    return g


for d in (HOME, STUDIO, TMP): d.mkdir(parents=True, exist_ok=True)
ENV = make_env(); code = 2; WORD = None; day = None; word = Path(WORK) / TREE / "word.txt"; res = OUT.parent / f"{DO}_{TREE}_{N}.json"
try:
    if DO == "install":
        g = ["git", "-c", "core.longpaths=true", "-c", "core.autocrlf=false", "-C", str(SRC)]; SRC.mkdir(exist_ok=True)
        for c in (["init", "-q"], ["remote", "add", "origin", A.repo], ["fetch", "-q", "--depth", "1", "origin", REF], ["checkout", "-q", "--detach", "FETCH_HEAD"]):
            q = subprocess.run(g + c, capture_output=True, text=True, env=dict(ENV, GIT_TERMINAL_PROMPT="0"), timeout=900)
            if q.returncode: raise RuntimeError(f"git {c}: {q.stderr[-900:]}")
        if not install("without_pytorch", ["--no-torch"], {}): raise RuntimeError("the installer failed")
        q = in_env('import json, importlib.util as u; print("JSON" + json.dumps({"torch": bool(u.find_spec("torch")), "unsloth": u.find_spec("unsloth").origin}))'); say("TORCH", TREE, q); res.write_text(json.dumps({**q, "install": RES["phases"]["without_pytorch"]["install"]}, indent=1))
        if q["torch"] or not os.path.samefile(q["unsloth"], SRC / "unsloth" / "__init__.py"): raise RuntimeError(f"not the install this test needs: {q}")
        code = 0
    else:
        p = json.loads(Path(WORK, "picks.json").read_text()) if Path(WORK, "picks.json").exists() else picks(); Path(WORK, "picks.json").write_text(json.dumps(p)); say("PICKS", p); WORD = word.read_text() if word.exists() else None
        t = time.time(); day = Day(TREE); word.write_text(WORD); day.R["steps"]["Studio starts"] = {"s": round(time.time() - t, 2)}; day.R["picks"] = p; day.mode("fit"); S = day.step
        h = day.a.call("GET", "/api/health")[1]; day.R["version"] = {k: h.get(k) for k in ("version", "studio_version")} if isinstance(h, dict) else str(h)[:200]; say("VERSION", TREE, day.R["version"])
        name = next((k for k in ("klein", "zimage", "qwen21") if k in p), None)
        if name:
            pick = tuple(p[name]); S(f"{name}: load", lambda: day.lod("picture", pick)); [S(f"{name}: picture {i + 1}, new prompt", lambda i=i: day.pic(i, 11 + i)) for i in range(3)]
            if "chat" in p:
                S("chat model beside it: load", lambda: day.lod("chat", tuple(p["chat"]))); S("chat model: answer", day.ask); S("chat model: same question again", day.ask); day.R["notes"]["beside chat"] = {**day.loaded(), "card": smi()}
                if not day.R["notes"]["beside chat"]["picture"]: S(f"{name}: load after the chat model", lambda: day.lod("picture", pick))
                S(f"{name}: picture 4, after the chat model", lambda: day.pic(3, 14)); day.R["notes"]["after picture 4"] = day.loaded()
            day.unload("images"); day.R["notes"]["after unload"] = {**day.loaded(), "card": smi(), "engines": engines(day.st)}
            S(f"{name}: load again", lambda: day.lod("picture", pick)); S(f"{name}: picture 5, after loading again", lambda: day.pic(4, 15)); say("NOTES", TREE, N, json.dumps(day.R["notes"]))
        day.clear()
        for v in p["videos"]:
            c, plan = day.a.call("POST", "/api/inference/video/download-plan", {"model_path": v[0], "gguf_filename": v[1], "model_kind": "gguf"}, timeout=300); need = (plan.get("total_bytes") or 0) / 1e9 if isinstance(plan, dict) else 0
            say("CLIP PLAN", v, c, round(need, 2), "GB missing", str(plan)[:300] if c != 200 else "")
            if c != 200 or DOWN[0] + need * 1e9 > CAP: day.R["notes"][f"video {v[0]}"] = f"not run: HTTP {c}, {need:.1f} GB missing"; continue
            if N == "2" and SLOW.exists(): day.R["notes"]["clip"] = "second round left out: a clip took more than 12 minutes"; say("CLIP left out", SLOW.read_text())
            elif S("video: load", lambda: day.lod("video", tuple(v))): S("video: clip of 49 frames, default size", day.clip)
            break
        code = 1 if FAIL else 0
except Exception as e: RES["test error"] = repr(e)[:2500]; say("TEST FAILED", TREE, repr(e)[:2500])
finally:
    if day:
        say("left after stop:", day.st.stop()); L = [re.sub(r"\x1b\[[0-9;]*m", "", l)[:600] for l in day.st.log.read_text(encoding="utf-8", errors="replace").splitlines()]
        bad = [l for l in L if re.search(r'"level": "(error|critical)"|Traceback|\bERROR\b|\[error|out of memory|DeviceLost|application control', l, re.I)]; day.R["log errors"] = bad[:40]; day.R["downloaded GB"] = round(DOWN[0] / 1e9, 2); day.R["test error"] = RES.get("test error"); res.write_text(json.dumps(day.R, indent=1))
        for l in bad[:12]: say("LOG ERROR", TREE, N, l)
    say("END", DO, TREE, N, "exit", code)
sys.exit(code)
