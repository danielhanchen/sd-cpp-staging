"""clean_light.py [--ref main] [--repo URL] [--out DIR] [--work DIR] [--areas a,b] [--skip-upgrade] [--keep]

Unsloth Studio on a clean machine: install WITHOUT PyTorch, use every area, add PyTorch to the same folder (what the app's button does:
UNSLOTH_NO_TORCH=0 and UNSLOTH_TORCH_UPGRADE=1), use every area again. The installer and the code are those of the given git ref (clone + --local).
Standard library only, Linux and Windows, no admin rights, everything in one folder that is deleted at the end.
Exit 1 when something that should work failed. Per area: the device lines of the engine's own log, and every GPU / PyTorch library its processes really loaded."""
import argparse, base64, json, math, os, platform, re, secrets, shutil, signal, socket, stat, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request
from pathlib import Path

WIN = os.name == "nt"; T0 = time.time()
A = argparse.ArgumentParser(); A.add_argument("--ref", default="main"); A.add_argument("--repo", default="https://github.com/unslothai/unsloth"); A.add_argument("--out", default="clean_out")
A.add_argument("--work"); A.add_argument("--areas"); A.add_argument("--skip-upgrade", action="store_true"); A.add_argument("--keep", action="store_true"); A.add_argument("--install-min", type=int, default=50); A = A.parse_args()
OUT = Path(A.out).resolve(); OUT.mkdir(parents=True, exist_ok=True)
W = Path(A.work or os.path.join(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir(), f"uslight{os.getpid()}")).resolve()
SRC, HOME, STUDIO, TMP = W / "src", W / "home", W / "st", W / "tmp"
RES = {"machine": {}, "phases": {}}; BAD = []; PHRASE = "needs PyTorch, which this install does not have"


def say(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)
def save(): (OUT / "results.json").write_text(json.dumps(RES, indent=1, default=str), encoding="utf-8")


def make_env():
    e = {}
    for k, v in os.environ.items():
        u = k.upper()
        # An outer Python, an outer Unsloth setting or a credential is not part of a clean machine.
        if u.startswith(("UNSLOTH", "CONDA", "PYTHON", "GITHUB_", "ACTIONS_", "KAGGLE_", "STUDIO", "HF_", "TRANSFORMERS_", "WANDB")) or re.search(r"TOKEN|SECRET|PASSWORD|API_KEY|CREDENTIAL", u): continue
        if u in ("VIRTUAL_ENV", "MPLBACKEND", "UV_CACHE_DIR", "UV_PYTHON", "UV_SYSTEM_PYTHON", "UV_CONSTRAINT", "UV_NO_CACHE", "UV_LINK_MODE", "UV_PROJECT_ENVIRONMENT", "PIP_CACHE_DIR", "PIP_CONSTRAINT", "PIP_TARGET"): continue
        e[k] = v
    venv = os.environ.get("VIRTUAL_ENV")
    pk = next((k for k in e if k.upper() == "PATH"), "PATH")
    parts = [p for p in e.get(pk, "").split(os.pathsep) if p and not (venv and os.path.normcase(p).startswith(os.path.normcase(venv)))]
    if not WIN:
        # Any request for admin rights is refused and written down.
        b = W / "bin"; b.mkdir(parents=True, exist_ok=True)
        for n in ("sudo", "pkexec", "su", "doas"):
            f = b / n; f.write_text(f'#!/bin/sh\necho "admin rights are blocked in this test: {n} $*" >&2\necho "{n} $*" >> "{OUT}/admin_asked.log"\nexit 1\n'); f.chmod(0o755)
        parts.insert(0, str(b))
        e.update(HOME=str(HOME), XDG_CONFIG_HOME=str(HOME / ".config"), XDG_DATA_HOME=str(HOME / ".local/share"), XDG_CACHE_HOME=str(HOME / ".cache"), TMPDIR=str(TMP), LANG="C.UTF-8", TERM="dumb")
    else:
        e.update(TEMP=str(TMP), TMP=str(TMP))
    e[pk] = os.pathsep.join(parts)
    e.update(UNSLOTH_STUDIO_HOME=str(STUDIO), UNSLOTH_SKIP_AUTOSTART="1", UNSLOTH_STUDIO_DISABLE_PUBLIC_CHECK="1", UNSLOTH_ISOLATE_UV_CACHE="1", UNSLOTH_VERBOSE="1", PYTHONUTF8="1",
             HF_HOME=os.environ.get("CLEAN_HF_HOME") or str(W / "hf"), npm_config_cache=str(W / "npm"))
    return e


# ---------------------------------------------------------------- measuring
def ps(cmd, t=60): return subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=t).stdout


def received():
    """Bytes this machine received so far (all programs), None when it cannot be read."""
    try:
        if WIN: return int(ps("(Get-NetAdapterStatistics | Measure-Object ReceivedBytes -Sum).Sum").strip())
        return sum(int(l.split(":")[1].split()[0]) for l in open("/proc/net/dev") if ":" in l and l.split(":")[0].strip() != "lo" and not l.strip().startswith(("veth", "docker", "br-")))
    except Exception: return None


def long(p): return "\\\\?\\" + str(p) if WIN and not str(p).startswith("\\\\") else str(p)


def size_mb(root, seen):
    n = 0
    for d, _, fs in os.walk(long(root)):
        for f in fs:
            try: s = os.stat(os.path.join(d, f), follow_symlinks=False)
            except OSError: continue
            if s.st_nlink > 1:
                if (s.st_dev, s.st_ino) in seen: continue
                seen.add((s.st_dev, s.st_ino))
            n += s.st_size
    return n


def sizes():
    """MB. Hard links count once, environment first, so 'install caches' is what the caches add."""
    seen = set(); venv = STUDIO / "unsloth_studio"; r = {"environment": size_mb(venv, seen)}
    cache = [p for p in (STUDIO / "cache", STUDIO / ".cache", HOME / ".cache", W / "npm") if p.exists()]
    r["install caches"] = sum(size_mb(p, seen) for p in cache)
    r["rest of the studio folder"] = sum(size_mb(p, seen) if p.is_dir() else p.stat().st_size for p in STUDIO.iterdir() if p not in cache and p != venv)
    r["clone with its web build"] = size_mb(SRC, seen)
    return {a: round(b / 1e6) for a, b in r.items()}


GPU = re.compile(r"libcudart|libcublas|libcuda\.so|nvcuda|cublas64|cudart64|ggml-(cuda|hip|vulkan|sycl|metal)|libamdhip|amdhip64|rocblas|hipblas|librocsparse|libvulkan\.so|vulkan-1\.dll|[\\/]torch[\\/]|torchvision|libtorch|torch_(cpu|cuda|python)", re.I)
TORCH = re.compile(r"[\\/]torch[\\/]|torchvision|libtorch|torch_(cpu|cuda|python)", re.I)
if WIN:
    import ctypes, ctypes.wintypes as w
    k = ctypes.WinDLL("kernel32", use_last_error=True); psapi = ctypes.WinDLL("psapi")
    k.OpenProcess.restype = w.HANDLE; k.OpenProcess.argtypes = (w.DWORD, w.BOOL, w.DWORD); k.CloseHandle.argtypes = (w.HANDLE,)
    psapi.EnumProcessModulesEx.argtypes = (w.HANDLE, ctypes.c_void_p, w.DWORD, ctypes.c_void_p, w.DWORD); psapi.GetModuleFileNameExW.argtypes = (w.HANDLE, w.HMODULE, w.LPWSTR, w.DWORD)
    class PE(ctypes.Structure): _fields_ = [("s", w.DWORD), ("u", w.DWORD), ("pid", w.DWORD), ("h", ctypes.c_size_t), ("m", w.DWORD), ("t", w.DWORD), ("pp", w.DWORD), ("b", w.LONG), ("f", w.DWORD), ("exe", w.WCHAR * 260)]
    k.CreateToolhelp32Snapshot.restype = w.HANDLE; k.Process32FirstW.argtypes = k.Process32NextW.argtypes = (w.HANDLE, ctypes.POINTER(PE))


def table():
    """[(pid, parent)] of every process."""
    if not WIN:
        r = []
        for p in os.listdir("/proc"):
            if p.isdigit():
                try: r.append((int(p), int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])))
                except (OSError, IndexError): pass
        return r
    s = k.CreateToolhelp32Snapshot(2, 0); e = PE(); e.s = ctypes.sizeof(PE); r = []; ok = k.Process32FirstW(s, ctypes.byref(e))
    while ok: r.append((e.pid, e.pp)); ok = k.Process32NextW(s, ctypes.byref(e))
    k.CloseHandle(s); return r


def family(root):
    kids = {}
    for p, pp in table(): kids.setdefault(pp, []).append(p)
    todo, got = [root], []
    while todo:
        x = todo.pop()
        if x not in got: got.append(x); todo += kids.get(x, [])
    return got


def libs(pid):
    """(program, {files it has loaded})"""
    if not WIN:
        exe = os.readlink(f"/proc/{pid}/exe"); L = set()
        for l in open(f"/proc/{pid}/maps"):
            x = l.split(None, 5)
            if len(x) > 5 and ".so" in x[5]: L.add(x[5].strip())
        return exe, L
    h = k.OpenProcess(0x410, False, pid)
    if not h: raise OSError("no access")
    try:
        m = (w.HMODULE * 4096)(); n = w.DWORD(); L = []
        if psapi.EnumProcessModulesEx(h, m, ctypes.sizeof(m), ctypes.byref(n), 3):
            for x in m[:min(4096, n.value // ctypes.sizeof(w.HMODULE))]:
                b = ctypes.create_unicode_buffer(2048); psapi.GetModuleFileNameExW(h, x, b, 2048); L.append(b.value)
        if not L: raise OSError("no modules")
        return L[0], set(L)
    finally: k.CloseHandle(h)


class Watch(threading.Thread):
    """Looks twice a second at every process of Studio: which GPU and PyTorch libraries it has loaded, and which engine programs ran."""
    def __init__(self, root): super().__init__(daemon=True); self.root, self.now, self.seen, self.live, self.halt = root, "start", {}, {}, False; self.start()
    def run(self):
        while not self.halt:
            for p in family(self.root):
                try: exe, L = libs(p)
                except OSError: continue
                n = os.path.basename(exe); self.live[n] = (p, exe, L)
                self.seen.setdefault(self.now, {}).setdefault(n, set()).update(x.replace(str(W), "~") for x in L if GPU.search(x))
            time.sleep(0.5)


# ---------------------------------------------------------------- Studio
class Api:
    def __init__(self, port): self.base, self.token = f"http://127.0.0.1:{port}", None
    def raw(self, method, path, data=None, ctype="application/json", timeout=900):
        h = {"Accept": "*/*", "Content-Type": ctype}
        if self.token: h["Authorization"] = "Bearer " + self.token
        try:
            with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(self.base + path, data, h, method=method), timeout=timeout) as r: return r.status, r.read()
        except urllib.error.HTTPError as e: return e.code, e.read()
    def call(self, method, path, body=None, timeout=900):
        c, b = self.raw(method, path, None if body is None else json.dumps(body).encode(), timeout=timeout); t = b.decode("utf-8", "replace")
        try: j = json.loads(t)
        except ValueError: return c, t
        for v in j.values() if isinstance(j, dict) and len(j) == 1 else ():   # a load of more than 15 s answers 200 first and puts its error into the body
            if isinstance(v, dict) and "status_code" in v and "detail" in v: return v["status_code"], {"detail": v["detail"]}
        return c, j
    def ok(self, method, path, body=None, **kw):
        c, r = self.call(method, path, body, **kw)
        if c != 200: raise RuntimeError(f"{method} {path} -> {c}: {str(r)[:1200]}")
        return r
    def form(self, path, fields, name, data, ctype):
        b = secrets.token_hex(16); p = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{a}"\r\n\r\n{v}\r\n'.encode() for a, v in fields.items())
        p += f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode() + data + f"\r\n--{b}--\r\n".encode()
        c, r = self.raw("POST", path, p, "multipart/form-data; boundary=" + b); return c, r.decode("utf-8", "replace")


def poll(fetch, done, limit, every=1.0):
    end, s = time.time() + limit, None
    while time.time() < end:
        s = fetch()
        if done(s): return s
        time.sleep(every)
    raise TimeoutError(f"still after {limit} s: {str(s)[:700]}")


def venv_python():
    for cfg in sorted(STUDIO.glob("*/pyvenv.cfg")):
        for p in ("Scripts/python.exe", "bin/python"):
            if (cfg.parent / p).exists(): return cfg.parent / p
    raise FileNotFoundError(f"no environment under {STUDIO}")


def in_env(code, timeout=600):
    r = subprocess.run([str(venv_python()), "-X", "utf8", "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", env=ENV, cwd=TMP, timeout=timeout)
    for l in r.stdout.splitlines()[::-1]:
        if l.startswith("JSON"): return json.loads(l[4:])
    raise RuntimeError(f"rc {r.returncode}: {(r.stderr or r.stdout)[-900:]}")


class Studio:
    def __init__(self, log):
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
        self.log = log; self.f = open(log, "ab"); self.api = Api(port)
        self.p = subprocess.Popen([str(STUDIO / "bin" / ("unsloth.cmd" if WIN else "unsloth")), "studio", "-H", "127.0.0.1", "-p", str(port)], stdin=subprocess.DEVNULL, stdout=self.f, stderr=subprocess.STDOUT, env=ENV, cwd=TMP, **kw)
    def ready(self, saved, limit=600):
        boot = STUDIO / "auth" / ".bootstrap_password"
        def up():
            if self.p.poll() is not None: raise RuntimeError(f"Studio ended with {self.p.returncode}: {self.log.read_text(encoding='utf-8', errors='replace')[-1500:]}")
            try: c, h = self.api.call("GET", "/api/health", timeout=5)
            except (OSError, ValueError): return None
            return (saved or (boot.read_text(encoding="utf-8").strip() if boot.exists() else "")) if c == 200 and isinstance(h, dict) and h.get("status") == "healthy" else None
        word = poll(up, bool, limit, 0.5); o = self.api.ok("POST", "/api/auth/login", {"username": "unsloth", "password": word}); self.api.token = o["access_token"]
        if o.get("must_change_password"):
            new = secrets.token_urlsafe(24); self.api.token = self.api.ok("POST", "/api/auth/change-password", {"current_password": word, "new_password": new})["access_token"]; return new
        return word
    def stop(self):
        fam = family(self.p.pid)
        if WIN: subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.p.pid)], capture_output=True)
        else:
            for s in (signal.SIGTERM, signal.SIGKILL):
                try: os.killpg(self.p.pid, s)
                except OSError: break
                try: self.p.wait(15); break
                except subprocess.TimeoutExpired: pass
        try: self.p.wait(30)
        except subprocess.TimeoutExpired: pass
        self.f.close(); time.sleep(1); now = {p for p, _ in table()}; left = [p for p in fam if p in now]
        for p in left:
            try: subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True) if WIN else os.kill(p, signal.SIGKILL)
            except OSError: pass
        return len(left)


# The lines in which an engine itself says where it computes.
DEV = re.compile(r"sd_cpp\.(vae_gpu|placement|loaded)|using device|using (CUDA|Vulkan|ROCm|HIP)\w* |model buffer size|offloaded \d+/\d+|ggml_(cuda|vulkan|hip)\w*:|(Vulkan|CUDA|ROCm)\d|found \d+ .*devices?|backend[ =:]|whisper_backend_init|audiocpp_server \(|no usable GPU|falling back|fallback|no GPU|cpu only|torch.*(cuda|cpu)|device[ =:]", re.I)


def device_lines(text, n=14):
    r = []
    for l in text.splitlines():
        l = re.sub(r"\x1b\[[0-9;]*m", "", l).strip().replace(str(W), "~")
        if DEV.search(l) and "TrainingBackend" not in l and l[:300] not in r: r.append(l[:300])
    return r[:n]


class Phase:
    def __init__(self, name):
        self.name = name; self.dir = OUT / name; self.dir.mkdir(exist_ok=True); self.R = RES["phases"].setdefault(name, {}).setdefault("areas", {}); self.undo = None; self.engine = None; self.torch = name != "without_pytorch"; f = SRC / "studio/backend/core/inference/torch_free.py"; self.strict = f.exists() and "def torch_required_for" in f.read_text(encoding="utf-8")   # a ref that promises one sentence for a missing PyTorch

    def engine_logs(self, area, since):
        """Copies each engine log written during this area (an engine deletes some of them when it is unloaded)."""
        got = []
        for root in (STUDIO, TMP, HOME):
            for d, ds, fs in os.walk(root):
                ds[:] = [x for x in ds if x not in ("unsloth_studio", "node_modules", "cache", ".cache", "hf", "llama.cpp", "bin", "site-packages")]
                for f in fs:
                    p = Path(d) / f
                    try:
                        if not f.endswith(".log") or f.startswith("server-") or p.stat().st_mtime < since or p.stat().st_size > 2e7: continue
                        t = p.read_bytes().decode("utf-8", "replace")
                    except OSError: continue
                    (self.dir / f"{area}__{f}").write_text(t, encoding="utf-8"); got.append((f, t))
        return got

    def check(self, n, f):
        self.w.live = {}; self.w.now = n; self.undo = None; t = time.time(); pos = self.st.log.stat().st_size; refused = n.endswith("(must refuse)")
        try: r = {"ok": True, "detail": f()}
        except Exception as e: r = {"ok": False, "detail": f"{type(e).__name__}: {e}"[:2500]}
        if refused: r = {"ok": True, "expected": "refused", "message": r["detail"]} if not r["ok"] else {"ok": True, "expected": "refused", "note": "it WORKED", "detail": r["detail"]}
        r["s"] = round(time.time() - t, 1); time.sleep(0.8)
        try:
            for name, text in self.engine_logs(re.sub(r"\W+", "_", n), t): r.setdefault("engine says", {})[name] = device_lines(text)
        except Exception as e: r["evidence problem"] = repr(e)[:400]
        try:
            if self.undo: self.undo()
        except Exception as e: r["unload problem"] = repr(e)[:400]
        with open(self.st.log, "rb") as h: h.seek(pos); r["studio log"] = device_lines(h.read().decode("utf-8", "replace"), 20)
        r["loaded"] = {a: sorted(b) for a, b in dict(self.w.seen.get(n, {})).items() if b}; r["programs"] = sorted(self.w.seen.get(n, {}))
        r["pytorch files loaded"] = {a: sum(bool(TORCH.search(x)) for x in b) for a, b in r["loaded"].items() if any(TORCH.search(x) for x in b)}
        if not self.torch and r["pytorch files loaded"]: r["ok"] = False; r["detail"] = f"PyTorch files loaded in an install without it: {r['pytorch files loaded']} | {r.get('detail')}"
        self.R[n] = r; save()
        if not r["ok"]: BAD.append(f"{self.name}: {n}")
        say("AREA", self.name, "|", n, "|", "ok" if r["ok"] else "FAILED", r["s"], "s", str(r.get("message") or r.get("detail"))[:900].replace("\n", " "))
        for a, L in r.get("engine says", {}).items():
            for l in L: say("     engine log", a, "|", l)
        for l in r["studio log"]: say("     studio log |", l)
        for a, L in r["loaded"].items(): say("     loaded", a, "|", " ".join(sorted({os.path.basename(x) for x in L if not TORCH.search(x)}))[:420], "| files of PyTorch:", r["pytorch files loaded"].get(a, 0))

    # ------------------------------------------------------------ areas
    def unload(self, m): self.undo = lambda: self.st.api.call("POST", "/api/inference/unload", {"model_path": m}, timeout=120)

    def health(self):
        t = time.time(); first = self.st.api.ok("GET", "/api/health"); h = first
        try: h = poll(lambda: self.st.api.ok("GET", "/api/health?detect_hardware=true"), lambda j: not j.get("hardware_detecting") and not j.get("torch_warm_in_progress") and (j.get("chat_only") is False or j.get("chat_only_reason")), 180)   # detect_hardware as the pages ask it: without it the measurement is put off
        except TimeoutError: h = self.st.api.ok("GET", "/api/health")
        x = {a: h.get(a) for a in ("version", "studio_version", "device_type", "chat_only", "chat_only_reason", "chat_only_detail", "cpu_training")}; x["first answer"] = {a: first.get(a) for a in ("chat_only", "chat_only_reason", "hardware_detecting", "hardware_detection_deferred")}; x["settled after s"] = round(time.time() - t, 1)
        c, s = self.st.api.call("GET", "/api/system/hardware"); (self.dir / "hardware.json").write_text(json.dumps(s, indent=1), encoding="utf-8"); x["hardware"] = str(s)[:600]
        if self.strict and not self.torch and first.get("chat_only_reason") != "no_torch": raise RuntimeError(f"the first answer does not say no_torch: {x}")
        if self.torch and h.get("chat_only") is not False: raise RuntimeError(f"still chat only after PyTorch was added: {x}")
        if not self.torch and h.get("chat_only") is not True: raise RuntimeError(f"not chat only without PyTorch: {x}")
        return x

    def answer(self, m):
        o = self.st.api.ok("POST", "/v1/chat/completions", {"model": m, "stream": False, "max_tokens": 24, "temperature": 0, "messages": [{"role": "user", "content": "Reply with one short sentence about sloths."}]})
        g = o["choices"][0]["message"]; t = (g.get("content") or g.get("reasoning_content") or "").strip()
        if not t: raise RuntimeError(f"empty answer {o}"[:900])
        return t[:160]

    def chat(self):
        m = "unsloth/Qwen3.5-0.8B-GGUF"; self.unload(m); self.st.api.ok("POST", "/api/inference/load", {"model_path": m, "gguf_variant": "UD-Q4_K_XL", "max_seq_length": 2048}, timeout=1800); return {"text": self.answer(m)}

    def safetensors(self):
        m = "unsloth/Qwen3-0.6B"; self.unload(m); self.st.api.ok("POST", "/api/inference/load", {"model_path": m, "max_seq_length": 1024, "load_in_4bit": False}, timeout=1800); return {"text": self.answer(m)}

    def speech(self):
        m = "audio-cpp/audio.cpp-gguf/Kokoro-82M-GGUF"; self.unload(m); self.st.api.ok("POST", "/api/inference/load", {"model_path": m}, timeout=1800); t = time.time()
        c, b = self.st.api.raw("POST", "/v1/audio/speech", json.dumps({"input": "The quick brown fox jumps over the lazy dog near the birch tree.", "response_format": "wav"}).encode())
        if c != 200 or b[:4] != b"RIFF" or len(b) < 50000: raise RuntimeError(f"speech {c}, {len(b)} bytes: {b[:900]!r}")
        (OUT / "speech.wav").write_bytes(b); return {"bytes": len(b), "s": round(time.time() - t, 2)}

    def dictation(self):
        q = {"model": "tiny", "engine": "gguf"}; a = self.st.api; self.undo = self.whisper_again; wav = OUT / "speech.wav"
        if not wav.exists(): raise RuntimeError("not run: the speech area made no recording")
        a.call("POST", "/api/inference/audio/stt/download", q); c, r = poll(lambda: a.call("POST", "/api/inference/audio/stt/load", q), lambda r: not (r[0] == 409 and "not downloaded" in str(r[1])), 420)
        if c != 200: raise RuntimeError(f"load {c} {r}")
        c, t = a.form("/v1/audio/transcriptions", {"model": "tiny", "language": "en", "engine": "gguf"}, "speech.wav", wav.read_bytes(), "audio/wav")
        if c != 200 or "fox" not in t.lower(): raise RuntimeError(f"{c} {t[:900]}")
        return {"text": t.strip()[:200], "status": str(a.call("GET", "/api/inference/audio/stt/status")[1])[:500]}

    def whisper_again(self):
        """Studio throws the output of whisper-server away. So: the same program with the same arguments (on Linux also the same environment) once more, to read its own words."""
        hit = next(((p, e, L) for n, (p, e, L) in list(self.w.live.items()) if n.lower().startswith("whisper-server")), None); line = None
        if hit:
            p, exe, L = hit; env = dict(ENV)
            if WIN: line = ps(f"(Get-CimInstance Win32_Process -Filter 'ProcessId={p}').CommandLine").strip(); pk = next((x for x in env if x.upper() == "PATH"), "PATH"); env[pk] = os.pathsep.join(sorted({os.path.dirname(x) for x in L if "\\windows\\" not in x.lower()}) + [env.get(pk, "")])
            else: line = [x for x in Path(f"/proc/{p}/cmdline").read_bytes().decode().split("\0") if x]; env = dict(x.split("=", 1) for x in Path(f"/proc/{p}/environ").read_bytes().decode("utf-8", "replace").split("\0") if "=" in x)
        self.st.api.call("POST", "/api/inference/audio/stt/unload", {}, timeout=120); N = RES["phases"][self.name].setdefault("whisper-server's own log", [])
        if not line: N.append("its process was not seen"); return
        f = self.dir / "dictation__whisper-server-again.log"
        with open(f, "wb") as h:
            q = subprocess.Popen(line, stdout=h, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, cwd=TMP)
            try: poll(lambda: f.read_bytes(), lambda b: b"listening" in b or b"(decode)" in b or q.poll() is not None, 60, 0.3)
            except TimeoutError: pass
            q.kill(); q.wait(30)
        N += device_lines(f.read_text(encoding="utf-8", errors="replace"))
        for l in N: say("     whisper-server's own log (same arguments, started again) |", l)

    def picture(self, engine=None):
        a = self.st.api; b = {"model_path": "unsloth/FLUX.2-klein-4B-GGUF", "gguf_filename": "flux-2-klein-4b-Q3_K_M.gguf", "model_kind": "gguf"}; self.undo = lambda: a.call("POST", "/api/inference/images/unload", {}, timeout=120)
        if engine: b["engine"] = engine
        a.ok("POST", "/api/inference/images/load", b, timeout=1800)
        def f():
            g = a.ok("GET", "/api/inference/images/load-progress")
            if g.get("error"): raise RuntimeError(str(g)[:1500])
            return a.ok("GET", "/api/inference/images/status")
        q = poll(f, lambda q: q.get("loaded"), 2400); t = time.time()
        j = a.ok("POST", "/api/inference/images/generate", {"prompt": "a red fox sitting in fresh snow beside a birch tree, photograph", "width": 512, "height": 512, "steps": 4, "guidance": 1.0, "seed": 7}, timeout=1800); s = round(time.time() - t, 1); im = (j.get("images") or [j])[0]
        x = im.get("b64_json") or im.get("image_b64") or im.get("image"); d = base64.b64decode(x.split(",")[-1]) if x else a.raw("GET", f"/api/inference/images/gallery/{im['id']}/file")[1]
        (self.dir / f"picture_{engine or 'auto'}.png").write_bytes(d); self.engine = q.get("engine")
        if len(d) < 60000: raise RuntimeError(f"the picture has only {len(d)} bytes")
        t = time.time(); a.ok("POST", "/api/inference/images/generate", {"prompt": "a red fox sitting in fresh snow beside a birch tree, photograph", "width": 512, "height": 512, "steps": 4, "guidance": 1.0, "seed": 8}, timeout=1800)
        return {"engine": q.get("engine"), "device": q.get("device"), "s": s, "second picture s": round(time.time() - t, 1), "bytes": len(d)}

    def picture_sdcpp(self): return self.picture("sd_cpp")

    def documents(self):
        a = self.st.api; T = "t" + self.name[:3]; text = "The code word of this page is BLUE HERON. It was chosen by the harbour master."
        c, r = a.form(f"/api/rag/threads/{T}/documents", {}, "note.txt", text.encode(), "text/plain")
        if c != 200: raise RuntimeError(f"upload {c} {r[:900]}")
        i = json.loads(r)["documentId"]
        def f():
            L = a.ok("GET", f"/api/rag/threads/{T}/documents"); L = L if isinstance(L, list) else L.get("documents", L); return [y for y in L if (y.get("id") or y.get("documentId")) == i]
        x = poll(f, lambda x: x and str(x[0].get("status")).lower() in ("ready", "completed", "done", "indexed", "failed", "error"), 900)
        if str(x[0].get("status")).lower() in ("failed", "error"): raise RuntimeError(str(x)[:900])
        s = a.ok("POST", "/api/rag/search", {"query": "Which secret word did they pick?", "thread_id": T, "mode": "dense"})
        if "BLUE HERON" not in str(s): raise RuntimeError(f"the search did not find it: {str(s)[:700]}")
        return {"status": x[0].get("status"), "found": str(s)[:220]}

    def recipes(self):
        a = self.st.api; rec = {"columns": [{"name": "n", "column_type": "sampler", "sampler_type": "category", "params": {"values": ["a", "b"]}}, {"name": "g", "column_type": "sampler", "sampler_type": "gaussian", "params": {"mean": 10, "stddev": 2}}, {"name": "out", "column_type": "expression", "expr": "hello {{ n }}"}]}; t = time.time(); first = []
        def v():
            r = a.call("POST", "/api/data-recipe/validate", {"recipe": rec}); first.append(r); return r
        c, r = poll(v, lambda r: r[0] != 503, 900); waited = round(time.time() - t, 1)
        if c != 200 or not r.get("valid"): raise RuntimeError(f"validate {c} {r}"[:1200])
        c, made = poll(lambda: a.call("POST", "/api/data-recipe/jobs", {"recipe": rec, "run": {"rows": 4, "execution_type": "full"}}), lambda r: r[0] != 409, 60)
        if c != 200: raise RuntimeError(f"jobs {c}: {made}"[:1200])
        j = made["job_id"]; e = poll(lambda: a.ok("GET", f"/api/data-recipe/jobs/{j}/status"), lambda s: s.get("status") in ("completed", "error", "failed", "cancelled"), 900)
        if e["status"] != "completed": raise RuntimeError(str({x: e.get(x) for x in ("status", "error", "message")})[:1500])
        rows = a.ok("GET", f"/api/data-recipe/jobs/{j}/dataset")["dataset"]
        if len(rows) != 4 or any(r["out"] != f"hello {r['n']}" for r in rows): raise RuntimeError(f"wrong rows {rows}"[:900])
        return {"rows": len(rows), "waited s for its packages": waited, "first answer": first[0][0], "it said": str(first[0][1])[:260] if first[0][0] == 503 else None}

    def training(self):
        a = self.st.api; d = STUDIO / "assets" / "datasets" / "uploads" / "clean_light.jsonl"; d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text("\n".join(json.dumps({"messages": [{"role": "user", "content": f"Question {i}: what is the word?"}, {"role": "assistant", "content": "The word is sloth."}]}) for i in range(16)) + "\n", encoding="utf-8")
        a.call("POST", "/api/train/reset", {})
        j = a.ok("POST", "/api/train/start", {"model_name": "unsloth/Qwen3-0.6B", "training_type": "LoRA/QLoRA", "format_type": "chatml", "local_datasets": [str(d)], "project_name": "clean-light", "load_in_4bit": True, "max_seq_length": 256, "max_steps": 5, "num_epochs": 0,
            "batch_size": 2, "gradient_accumulation_steps": 1, "learning_rate": "2e-4", "lora_r": 8, "lora_alpha": 16, "save_steps": 10000, "random_seed": 3407, "warmup_steps": 0})
        if j.get("status") not in ("queued", "pending"): raise RuntimeError(f"start: {j}"[:1500])
        def f():
            c, s = a.call("GET", "/api/train/status"); return s if isinstance(s, dict) else {"phase": f"http {c}"}
        e = poll(f, lambda s: s.get("phase") in ("completed", "error", "stopped"), 2400); L = [x for x in ((e.get("metric_history") or {}).get("loss") or []) if x is not None]
        if e["phase"] != "completed" or len(L) < 5 or not all(math.isfinite(x) for x in L): raise RuntimeError(f"{e.get('phase')}: message={e.get('message')!r} error={e.get('error')!r} losses {L}")
        return {"losses": [round(x, 4) for x in L]}

    def llama_starts(self): return sorted(str(p) for p in STUDIO.rglob("llama-*-port-*.log") if "unsloth_studio" not in p.parts)

    def refusals(self):
        """A GGUF model is loaded, then everything that needs PyTorch is asked for: each answer must be HTTP 400 with the one sentence, and the GGUF model must still answer afterwards without a new start."""
        a = self.st.api; m = "unsloth/Qwen3.5-0.8B-GGUF"; self.unload(m); a.ok("POST", "/api/inference/load", {"model_path": m, "gguf_variant": "UD-Q4_K_XL", "max_seq_length": 2048}, timeout=1800); before = self.answer(m); starts = self.llama_starts()
        d = STUDIO / "assets" / "datasets" / "uploads" / "clean_light.jsonl"; d.parent.mkdir(parents=True, exist_ok=True); d.write_text(json.dumps({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}) + "\n", encoding="utf-8")
        st = {"model_path": "unsloth/Qwen3-0.6B", "max_seq_length": 1024, "load_in_4bit": False}; wan = {"model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"}; tr = {"model": "tiny", "engine": "transformers"}; o, bad = {}, []
        for n, path, body in (("safetensors /validate", "/api/inference/validate", st), ("safetensors /load", "/api/inference/load", st), ("training", "/api/train/start", {"model_name": "unsloth/Qwen3-0.6B", "training_type": "LoRA/QLoRA", "format_type": "chatml", "local_datasets": [str(d)], "project_name": "clean-light", "load_in_4bit": True, "max_seq_length": 256, "max_steps": 5, "num_epochs": 0, "batch_size": 2, "learning_rate": "2e-4"}),
                              ("video", "/api/inference/video/load", wan), ("export", "/api/export/load-checkpoint", {"checkpoint_path": "unsloth/Qwen3-0.6B"}), ("Transformers dictation download", "/api/inference/audio/stt/download", tr), ("Transformers dictation load", "/api/inference/audio/stt/load", tr)):
            c, r = a.call("POST", path, body, timeout=300); t = r.get("detail", r) if isinstance(r, dict) else r; o[n] = f"HTTP {c}: {str(t)[:420]}"; good = c == 400 and PHRASE in str(t) and "No module named" not in str(r)
            if n == "safetensors /validate" and c == 200: good = "engine" in str(r); o[n] += " (passed on, allowed when a separate engine such as vLLM is offered)"
            say("     refusal", n, "|", "ok" if good else "WRONG", "|", o[n]); bad += [] if good else [n]
        after = self.answer(m); o["GGUF chat before"] = before; o["GGUF chat after"] = after; o["new starts of llama-server"] = len(set(self.llama_starts()) - set(starts))
        if o["new starts of llama-server"]: bad.append("the GGUF model was started again")
        if bad: raise RuntimeError(f"wrong: {bad} | {o}")
        return o

    def dictation_tf(self):
        q = {"model": "tiny", "engine": "transformers"}; a = self.st.api; self.undo = lambda: a.call("POST", "/api/inference/audio/stt/unload", {}, timeout=120)
        a.call("POST", "/api/inference/audio/stt/download", q); c, r = poll(lambda: a.call("POST", "/api/inference/audio/stt/load", q), lambda r: not (r[0] == 409 and "not downloaded" in str(r[1])), 420)
        if c != 200: raise RuntimeError(f"load {c} {r}")
        c, t = a.form("/v1/audio/transcriptions", {"model": "tiny", "language": "en", "engine": "transformers"}, "speech.wav", (OUT / "speech.wav").read_bytes(), "audio/wav")
        if c != 200 or "fox" not in t.lower(): raise RuntimeError(f"{c} {t[:900]}")
        return {"text": t.strip()[:200], "device": str((a.call("GET", "/api/inference/audio/stt/status")[1] or {}).get("transformers", {}).get("device"))}

    def export(self):
        a = self.st.api; L = sorted((p for p in STUDIO.rglob("adapter_config.json") if "unsloth_studio" not in p.parts), key=lambda p: p.stat().st_mtime)
        if not L: raise RuntimeError("not run: the training left no adapter")
        self.undo = lambda: a.call("POST", "/api/export/cleanup", {}, timeout=300); a.ok("POST", "/api/export/load-checkpoint", {"checkpoint_path": str(L[-1].parent)}, timeout=1800)
        v = a.call("GET", "/api/system/hardware")[1]; c, plan = a.call("POST", "/api/inference/video/download-plan", {"model_path": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"})
        if not v.get("video_supported") or PHRASE in str(plan): raise RuntimeError(f"video: {v.get('video_unsupported_message')} {c} {str(plan)[:500]}")
        return {"adapter loaded for export": L[-1].parent.name, "video supported": v.get("video_supported"), "video plan": f"HTTP {c}, reason {plan.get('incompatible_reason') if isinstance(plan, dict) else plan}"}

    def silent(self):
        hit = [l[:300] for l in self.st.log.read_text(encoding="utf-8", errors="replace").splitlines() if "needs PyTorch" in l]; hit += [f"{n}: {r}"[:300] for n, r in self.R.items() if "needs PyTorch" in str(r)]; hit += [x for x in (str(self.st.api.call("GET", p)[1]) for p in ("/api/health", "/api/system/hardware")) if "needs PyTorch" in x or "no_torch" in x]
        if hit: raise RuntimeError(f"still said after the upgrade: {hit[:5]}")
        return "no answer and no log line says it"

    def run(self):
        global WORD
        L = [("health", self.health), ("chat", self.chat), ("speech", self.speech), ("dictation", self.dictation), ("picture", self.picture), ("documents", self.documents), ("data recipes", self.recipes)]
        L += [("picture with sd.cpp", self.picture_sdcpp), ("safetensors chat", self.safetensors), ("training 4-bit", self.training), ("dictation with Transformers", self.dictation_tf), ("export and video ready", self.export), ("nothing says it needs PyTorch", self.silent)] if self.torch else [("refusals with a GGUF loaded", self.refusals)] if self.strict else [("safetensors chat (must refuse)", self.safetensors), ("training 4-bit (must refuse)", self.training)]
        P = RES["phases"][self.name]
        try:
            P["packages"] = in_env("""
import json, importlib.metadata as m, importlib.util as u
n = {(d.metadata["Name"] or "").lower().replace("_", "-"): d.version for d in m.distributions()}; o = u.find_spec("unsloth")
print("JSON" + json.dumps({"count": len(n), "torch can be found": bool(u.find_spec("torch")), "unsloth is at": o and o.origin, **{a: b for a, b in sorted(n.items()) if a.startswith(("unsloth", "torch", "nvidia", "triton", "diffusers", "transformers", "bitsandbytes", "rocm"))}}))"""); say("packages", self.name, P["packages"])
            if self.torch: P["pytorch"] = in_env('import json, torch; print("JSON" + json.dumps({"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cuda": torch.version.cuda, "sees a GPU": torch.cuda.is_available(), "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}))'); say("pytorch", P["pytorch"])
        except Exception as e: P["packages problem"] = repr(e)[:900]; BAD.append(f"{self.name}: packages"); say("packages FAILED", repr(e)[:900])
        if not self.torch and (P.get("packages") or {}).get("torch can be found"): BAD.append("without_pytorch: PyTorch is installed")
        t = time.time(); self.st = Studio(self.dir / "studio.log"); self.w = Watch(self.st.p.pid)
        try:
            WORD = self.st.ready(WORD); P["start s"] = round(time.time() - t, 1); say("Studio started in", P["start s"], "s")
            for n, f in L:
                if A.areas and not any(n.startswith(x) for x in A.areas.split(",")): continue
                if n == "picture with sd.cpp" and self.engine == "sd_cpp": continue
                if self.st.p.poll() is not None: self.R[n] = {"ok": False, "detail": f"Studio is gone, exit code {self.st.p.returncode}"}; BAD.append(f"{self.name}: {n}"); say("AREA", n, "FAILED: Studio is gone"); continue
                self.check(n, f)
        except Exception as e: P["start error"] = repr(e)[:2500]; BAD.append(f"{self.name}: start"); say("start FAILED", repr(e)[:2500])
        finally: self.w.halt = True; self.w.join(5); P["processes left after stop"] = self.st.stop(); save()


WORD = None


def install(name, args, extra):
    P = RES["phases"].setdefault(name, {}); log = OUT / f"install_{name}.log"; b, t = received(), time.time()
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SRC / "install.ps1"), "--local", *args] if WIN else ["bash", str(SRC / "install.sh"), "--local", *args]
    try:
        with open(log, "wb") as f: rc = subprocess.run(cmd, cwd=SRC, env=dict(ENV, **extra), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=A.install_min * 60).returncode
    except subprocess.TimeoutExpired: rc = "not ready in time"
    s = round(time.time() - t); a = received(); P["install"] = {"command": " ".join(["installer", "--local", *args]) + " " + str(extra), "exit": rc, "s": s, "MB received by the machine": round((a - b) / 1e6) if a and b else None, "MB on disk": sizes()}; save()
    say("INSTALL", name, P["install"]); T = log.read_bytes().decode("utf-8", "replace").splitlines()
    for l in [x for x in T if re.search(r"torch|gpu|rocm|cuda|vulkan|warn|error|skipp|llama\.cpp|whisper|audio\.cpp|stable-diff|admin", x, re.I) and not re.search(r"\d% \(|dist/assets|linux_cuda_selection: (accept|reject)|chunkSize|VITE_|Downloading", x)][:60]: say("   ", l.strip()[:220])
    if rc != 0:
        BAD.append(f"install {name}"); say("last lines:"); [print("   ", x[:300]) for x in T[-40:]]
    return rc == 0


def forced(fn, p, e):
    try: os.chmod(p, stat.S_IWRITE); fn(p)
    except OSError: pass


for d in (HOME, STUDIO, TMP): d.mkdir(parents=True, exist_ok=True)
ENV = make_env(); du = shutil.disk_usage(W); M = RES["machine"]
M.update(system=platform.platform(), python=sys.version.split()[0], folder=str(W), free_gb=round(du.free / 1e9), cpus=os.cpu_count(), admin=(bool(ctypes.windll.shell32.IsUserAnAdmin()) if WIN else os.geteuid() == 0))
try: M["cards"] = ps("Get-CimInstance Win32_VideoController | % { $_.Name + ' driver ' + $_.DriverVersion }").split("\n") if WIN else subprocess.run("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1; ls -l /dev/kfd /dev/dri 2>&1 | head; id -nG", shell=True, capture_output=True, text=True).stdout.split("\n")
except Exception as e: M["cards"] = repr(e)
say("machine", M); code = 2
try:
    g = ["git", "-c", "core.longpaths=true", "-C", str(SRC)]; SRC.mkdir(); t = time.time()
    for c in (["init", "-q"], ["remote", "add", "origin", A.repo], ["fetch", "-q", "--depth", "1", "origin", A.ref], ["checkout", "-q", "--detach", "FETCH_HEAD"]):
        q = subprocess.run(g + c, capture_output=True, text=True, env=dict(ENV, GIT_TERMINAL_PROMPT="0"), timeout=900)
        if q.returncode: raise RuntimeError(f"git {c}: {q.stderr[-900:]}")
    RES["code"] = {"repo": A.repo, "ref": A.ref, "sha": subprocess.run(g + ["rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(), "how": "clone of that ref, its own installer with --local (not the PyPI package)", "clone s": round(time.time() - t)}; say("code", RES["code"])
    if install("without_pytorch", ["--no-torch"], {}): Phase("without_pytorch").run()
    if not A.skip_upgrade:
        if install("after_adding_pytorch", [], {"UNSLOTH_NO_TORCH": "0", "UNSLOTH_TORCH_UPGRADE": "1"}): Phase("after_adding_pytorch").run()
    code = 1 if BAD else 0
except Exception as e: RES["test error"] = repr(e)[:2500]; say("TEST FAILED", repr(e)[:2500])
finally:
    if not A.keep:
        for _ in range(5):
            shutil.rmtree(long(W), onerror=forced)
            if not W.exists(): break
            time.sleep(2)
        RES["folder deleted"] = not W.exists(); say("folder deleted:", RES["folder deleted"])
    RES["failed"] = BAD; save()
    print("\n| area | without PyTorch | after adding PyTorch |\n|---|---|---|"); X = [RES["phases"].get(n, {}).get("areas", {}) for n in ("without_pytorch", "after_adding_pytorch")]
    for n in dict.fromkeys([*X[0], *X[1]]): print(f"| {n} |", " | ".join("-" if n not in x else ("refused" if x[n].get("message") else "ok" if x[n]["ok"] else "FAILED") + f" {x[n].get('s')} s" for x in X), "|")
    say("RESULT", "TEST ERROR" if code == 2 else "FAILED " + str(BAD) if BAD else "everything that should work works", "| exit", code)
sys.exit(code)
