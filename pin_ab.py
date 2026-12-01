#!/usr/bin/env python3
"""A/B two unslothai/stable-diffusion.cpp release pins with sd-cli directly (stdlib only, Linux + Windows).

Per backend asset: download both tags' zip, sha256 vs the release digest, extract, --list-devices, then per case
render in ABBA order (A = old pin, B = new pin), one fresh sd-cli per run with a hard timeout (process tree killed).
Records file sha256, decoded-pixel sha256, sampling seconds, s/step, PSNR of every B render against the first A.
Writes --out JSON after every run. Studio's --flash-attn argv is always passed. With -v, ggml-metal's
"compiling pipeline" lines name every flash-attention pipeline a run used (kvpad=1 = KV length not a multiple of 64).
"""
from __future__ import annotations

import argparse, hashlib, json, math, os, platform, re, struct, subprocess, sys, threading, time, zipfile, zlib
from pathlib import Path

REPO = "unslothai/stable-diffusion.cpp"
A, B = "master-982-0518b34-u9213d05", "master-982-0518b34-ufb9acea"
# sha256 digests from the GitHub release API (assets[].digest).
DIGESTS = {
    (B, "win-vulkan"): "d1fe8779794c3fb71cf221bf29a7cb2b298887cc69a7de4d31bcbf36ba5fc2de",
    (B, "win-cpu"): "3cd81bc874545921dfbb0ac60e420e70a7cd9a3cf3f846175b012053a258b645",
    (B, "linux-vulkan"): "208fc44232ea32f4fa04d3ce7cc423d7f7be64794292dd7a16350d21c19222e1",
    (B, "win-cpu-arm64"): "3413a34626763e41be911e97eb535b48130b77d39b0635f1e7899cf25f075ead",
    (B, "mac-metal"): "ce2aa0e28fa07567510cb25ee3e018b93377a3dd42a521ad5468f93da8496f7e",
    (B, "win-cuda13-newer"): "e25c5b624ae06e90583da530e75ccf62f5e21cd3f7efb87dfbdf0e19c3560435",
    (B, "win-cuda12-newer"): "894d18f0ecc88f900a47bd30679434393656e0c4993171ae4071b259662806cc",
    (B, "linux-cpu"): "c3aafb65ae7b2c60785516fcceb91e4502d8e2f7e7307a35a74508a7d957625f",
    (A, "linux-cpu"): "88d0d7c840b8ee8ae5477e7e9a0a54b3b499f3d9e188b4d0fb07d5eba9e37185",
    (B, "linux-cpu-arm64"): "ee5bf2f0f21ea5d8940e26436c74a0762f552f31ed3eefb809b1d8b46afeb022",
    (A, "linux-cpu-arm64"): "6dfe16e5678eca684ab1fbe985eed8a72e007c7eb685901205e94672af02bab0",
    (A, "win-vulkan"): "2c1fafefd1fcd36a7061cdcd09e0fec2b03b9977458faad168cf729d03e8ca3f",
    (A, "win-cpu"): "9e2c360af821c7cc66842c36d9dc2505846eef3a2ee8447d8636805829a7dd14",
    (A, "linux-vulkan"): "b99f2b9853181917326b1e149715e0eadaebfeafaf65676a25b7b27f73ba3393",
    (A, "win-cpu-arm64"): "5dccb42b7ba2562ba1394d57b924db522e62ace96764b879e06dc65f89a012d2",
    (A, "mac-metal"): "6074e6ba3c98222249b18f2982fd0814ef1ff656ba24b2e6bddafb353c80891d",
    (A, "win-cuda13-newer"): "e52da970614991667d2f6b43cf87b4750908b0f88e44517538c869a38a64db29",
    (A, "win-cuda12-newer"): "e3226b0307dc41a9425b2772592cc5d7b33c1561230c7c9a612ded70a8f746ef",
}
ASSET = {"linux-cpu": "bin-Linux-Ubuntu-22.04-x86_64.zip", "linux-cpu-arm64": "bin-Linux-Ubuntu-24.04-aarch64.zip", "win-vulkan": "bin-win-vulkan-x64.zip", "win-cpu": "bin-win-cpu-x64.zip",
         "linux-vulkan": "bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip", "win-cpu-arm64": "bin-win-cpu-arm64.zip",
         "mac-metal": "bin-Darwin-macOS-arm64.zip", "win-cuda13-newer": "windows-x64-cuda13-newer.zip",
         "win-cuda12-newer": "windows-x64-cuda12-newer.zip"}
HF = "https://huggingface.co"
FILES = {  # unsloth/* only, fetched without any token
    "z_dit": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"),
    "k_dit": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"),
    "qwen3": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"),
    "ae": ("unsloth/FLUX.1-schnell", "ae.safetensors"),
    "f2vae": ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"),
}
STUDIO_FA = ["--flash-attn", "off,diffusion=on,te=auto"]  # Studio's flash-attention argv
RX_PIPE = re.compile(r"compiling pipeline: base = '([^']*flash_attn_ext[^']*)', name = '([^']*)'")
PROMPT = "a red fox in snow"
STEPS = {"klein4b": 4, "zimage": 8}
RX_SAMPLING = re.compile(r"sampling completed, taking ([0-9.]+)(m?s)")
RX_GEN = re.compile(r"generate_image completed in ([0-9.]+)(m?s)")


def say(m):
    print(f"[pin_ab {time.strftime('%H:%M:%S')}] {m}", flush=True)


def wjson(p: Path, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(o, indent=1, default=str), encoding="utf-8")
    os.replace(t, p)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 22), b""):
            h.update(c)
    return h.hexdigest()


def fetch(url: str, dest: Path, timeout_s: int) -> dict:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"url": url, "cached": True}
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k.upper() and "AUTH" not in k.upper()}
    t0 = time.time()
    try:
        rc = subprocess.run(["curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5",
                             "-o", str(dest) + ".part", url], env=env, timeout=timeout_s).returncode
    except subprocess.TimeoutExpired:
        return {"url": url, "error": f"timeout {timeout_s}s"}
    if rc != 0:
        return {"url": url, "error": f"curl rc={rc}"}
    os.replace(str(dest) + ".part", dest)
    return {"url": url, "bytes": dest.stat().st_size, "seconds": round(time.time() - t0, 1)}


def kill_tree(p: subprocess.Popen):
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
    else:
        try:
            os.killpg(p.pid, 9)
        except Exception:
            p.kill()


def run(cmd, log: Path, timeout_s: int, env=None) -> dict:
    t0 = time.time()
    kw = {"creationflags": 0x00000200} if os.name == "nt" else {"start_new_session": True}
    with open(log, "w", encoding="utf-8", errors="replace") as fh:
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, **kw)
        try:
            rc = p.wait(timeout=timeout_s)
            to = False
        except subprocess.TimeoutExpired:
            kill_tree(p)
            try:
                p.wait(timeout=30)
            except Exception:
                pass
            rc, to = None, True
    return {"rc": rc, "timed_out": to, "wall_s": round(time.time() - t0, 3)}


def png_pixels(p: Path):
    """Minimal PNG decoder (8-bit, non-interlaced, color types 0/2/4/6). Returns (w, h, channels, bytes)."""
    d = p.read_bytes()
    assert d[:8] == b"\x89PNG\r\n\x1a\n"
    i, idat, hdr = 8, b"", None
    while i < len(d):
        n = struct.unpack(">I", d[i:i + 4])[0]
        t = d[i + 4:i + 8]
        c = d[i + 8:i + 8 + n]
        if t == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", c)
        elif t == b"IDAT":
            idat += c
        i += 12 + n
    w, h, bd, ct, _, _, il = hdr
    assert bd == 8 and il == 0, hdr
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    raw = zlib.decompress(idat)
    stride = w * ch
    out = bytearray(h * stride)
    prev = bytearray(stride)
    pos = 0
    for y in range(h):
        f = raw[pos]
        line = bytearray(raw[pos + 1:pos + 1 + stride])
        pos += 1 + stride
        for x in range(stride):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + ((a + b) >> 1)) & 255
            elif f == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                line[x] = (line[x] + pr) & 255
        out[y * stride:(y + 1) * stride] = line
        prev = line
    return w, h, ch, bytes(out)


def psnr(x: bytes, y: bytes):
    if len(x) != len(y):
        return None
    se = sum((a - b) * (a - b) for a, b in zip(x, y))
    if se == 0:
        return math.inf
    return 10 * math.log10(255 * 255 / (se / len(x)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--backends", required=True, help="comma list of " + ",".join(ASSET))
    ap.add_argument("--budget-min", type=float, default=48.0)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--order", default="ABBA", help="pin order per case, e.g. ABBA or ABABAB")
    ap.add_argument("--cases", default="klein4b,zimage")
    ap.add_argument("--extra", default="", help="extra sd-cli args per backend, e.g. mac-metal='--conv-direct off,vae=on'")
    ap.add_argument("--run-timeout", default="linux-cpu=900,linux-cpu-arm64=900,win-vulkan=300,linux-vulkan=300,win-cpu=600,win-cpu-arm64=900,mac-metal=300,win-cuda13-newer=300,win-cuda12-newer=300")
    a = ap.parse_args()
    t_start = time.time()
    deadline = t_start + a.budget_min * 60
    work, outp = Path(a.work), Path(a.out)
    rto = {k: int(v) for k, v in (x.split("=") for x in a.run_timeout.split(","))}
    backends = a.backends.split(",")
    rec = {"host": platform.node(), "os": platform.platform(), "pins": {"A": A, "B": B}, "prompt": PROMPT,
           "steps": STEPS, "size": a.size, "order": a.order, "fa": STUDIO_FA, "seed": 42, "rng": "cpu", "backends": {}, "fetch": {}}
    # models in parallel with bundles
    models, mres = {}, {}

    def getm(k, repo, name):
        dest = work / "models" / repo.replace("/", "__") / name
        models[k] = str(dest)
        try:
            mres[k] = fetch(f"{HF}/{repo}/resolve/main/{name}", dest, 1800)
            if "error" not in mres[k]:
                mres[k]["sha256"] = sha256(dest)
        except Exception as e:  # noqa: BLE001
            mres[k] = {"error": repr(e)}
    ths = [threading.Thread(target=getm, args=(k, r, n)) for k, (r, n) in FILES.items()]
    [t.start() for t in ths]
    bins = {}
    for be in backends:
        for tag in (A, B):
            asset = f"sd-{tag}-{ASSET[be]}"
            dest = work / "bundles" / asset
            f = fetch(f"https://github.com/{REPO}/releases/download/{tag}/{asset}", dest, 900)
            got = sha256(dest) if dest.is_file() else None
            f["sha256"] = {"want": DIGESTS[(tag, be)], "got": got, "match": got == DIGESTS[(tag, be)]}
            rec["fetch"][f"{be}/{tag}"] = f
            if not f["sha256"]["match"]:
                say(f"SHA MISMATCH {asset}: {f['sha256']}")
                continue
            xd = work / "x" / be / tag
            with zipfile.ZipFile(dest) as z:
                z.extractall(xd)
            name = "sd-cli.exe" if os.name == "nt" else "sd-cli"
            c = sorted(xd.rglob(name))
            if c:
                if os.name != "nt":
                    for q in c[0].parent.iterdir():
                        q.chmod(0o755)
                bins[(be, tag)] = c[0]
                lg = work / "logs" / f"listdev_{be}_{tag}.log"
                lg.parent.mkdir(parents=True, exist_ok=True)
                r = run([str(c[0]), "--list-devices"], lg, 60)
                r["out"] = lg.read_text(encoding="utf-8", errors="replace")[-1500:]
                rec["fetch"][f"{be}/{tag}"]["list_devices"] = r
            say(f"bundle {be}/{tag}: sha ok, binary {c[0] if c else None}")
    [t.join() for t in ths]
    rec["models"] = {k: {"repo": FILES[k][0], "file": FILES[k][1], **mres[k]} for k in FILES}
    say(f"models: {json.dumps(mres)}")
    wjson(outp, rec)
    if any("error" in v for v in mres.values()):
        rec["fatal"] = "model fetch failed"
        wjson(outp, rec)
        return 2
    m = models
    cases = {
        "klein4b": ["--diffusion-model", m["k_dit"], "--vae", m["f2vae"], "--vae-format", "flux2", "--llm", m["qwen3"]],
        "zimage": ["--diffusion-model", m["z_dit"], "--vae", m["ae"], "--llm", m["qwen3"]],
    }
    cases = {k: v for k, v in cases.items() if k in a.cases.split(",")}
    extra = {}
    for item in filter(None, a.extra.split(";")):
        k, v = item.split("=", 1)
        extra[k] = v.split()
    rec["extra"] = extra
    for be in backends:
        bres = rec["backends"].setdefault(be, {})
        for case, argv in cases.items():
            runs = []
            bres[case] = {"runs": runs}
            for i, (pin, tag) in enumerate((p, A if p == "A" else B) for p in a.order):
                if (be, tag) not in bins:
                    runs.append({"pin": pin, "skipped": "no verified binary"})
                    continue
                if time.time() > deadline:
                    runs.append({"pin": pin, "skipped": "budget exhausted"})
                    continue
                d = work / "renders" / be / case
                d.mkdir(parents=True, exist_ok=True)
                png = d / f"{i}_{pin}.png"
                lg = work / "logs" / f"{be}_{case}_{i}_{pin}.log"
                cmd = [str(bins[(be, tag)]), "-M", "img_gen", *argv, "-p", PROMPT, "-W", str(a.size), "-H", str(a.size),
                       "--steps", str(STEPS[case]), "--cfg-scale", "1.0", "--seed", "42", "--rng", "cpu",
                       *STUDIO_FA, *extra.get(be, []), "-o", str(png), "-v"]
                say(f"{be} {case} #{i} pin {pin}")
                r = run(cmd, lg, rto[be])
                r.update(pin=pin, order=i)
                txt = lg.read_text(encoding="utf-8", errors="replace")
                v = [float(x) / (1000.0 if u == "ms" else 1.0) for x, u in RX_SAMPLING.findall(txt)]
                g = [float(x) / (1000.0 if u == "ms" else 1.0) for x, u in RX_GEN.findall(txt)]
                r["sampling_s"] = v[-1] if v else None
                r["s_per_step"] = round(v[-1] / STEPS[case], 4) if v else None
                r["fa_pipelines"] = sorted({nm for _, nm in RX_PIPE.findall(txt)})
                r["fa_tensor_kvpad"] = any("flash_attn_ext_tensor" in nm and "kvpad=1" in nm for nm in r["fa_pipelines"])
                r["fa_any_kvpad"] = any("kvpad=1" in nm for nm in r["fa_pipelines"])
                r["generate_s"] = g[-1] if g else None
                r["vulkan_in_log"] = "Vulkan0" in txt or "ggml_vulkan" in txt
                r["cuda_in_log"] = "CUDA0" in txt or "ggml_cuda" in txt
                r["metal_in_log"] = "MTL0" in txt or "ggml_metal" in txt
                r["log_tail"] = txt[-800:] if r["rc"] != 0 else None
                if png.is_file():
                    r["file_sha256"] = sha256(png)
                    try:
                        w, h, ch, px = png_pixels(png)
                        r["pixel_sha256"] = hashlib.sha256(px).hexdigest()
                        r["dims"] = [w, h, ch]
                    except Exception as e:
                        r["decode_error"] = repr(e)
                runs.append(r)
                say(f"  rc={r['rc']} to={r['timed_out']} s/step={r['s_per_step']} px={str(r.get('pixel_sha256'))[:12]} file={str(r.get('file_sha256'))[:12]}")
                wjson(outp, rec)
            ok = [r for r in runs if r.get("pixel_sha256")]
            pa = [r for r in ok if r["pin"] == "A"]
            pb = [r for r in ok if r["pin"] == "B"]
            s = {"n_A": len(pa), "n_B": len(pb),
                 "pixel_hashes": sorted({r["pixel_sha256"] for r in ok}),
                 "file_hashes": sorted({r["file_sha256"] for r in ok}),
                 "A_repeat_identical": len({r["pixel_sha256"] for r in pa}) == 1 if pa else None,
                 "B_repeat_identical": len({r["pixel_sha256"] for r in pb}) == 1 if pb else None,
                 "A_s_per_step": [r["s_per_step"] for r in pa], "B_s_per_step": [r["s_per_step"] for r in pb],
                 "A_generate_s": [r["generate_s"] for r in pa], "B_generate_s": [r["generate_s"] for r in pb],
                 "A_tensor_kvpad": sorted({r["fa_tensor_kvpad"] for r in pa}), "B_tensor_kvpad": sorted({r["fa_tensor_kvpad"] for r in pb})}
            s["AB_pixel_identical"] = (len(s["pixel_hashes"]) == 1) if (pa and pb) else None
            s["AB_file_identical"] = (len(s["file_hashes"]) == 1) if (pa and pb) else None
            if pa and pb and not s["AB_pixel_identical"]:
                ref = png_pixels(work / "renders" / be / case / f"{pa[0]['order']}_A.png")[3]
                s["psnr_vs_first_A"] = {f"{r['order']}_{r['pin']}": psnr(ref, png_pixels(work / "renders" / be / case / f"{r['order']}_{r['pin']}.png")[3]) for r in ok}
            bres[case]["summary"] = s
            say(f"SUMMARY {be} {case}: {json.dumps(s, default=str)}")
            wjson(outp, rec)
    rec["elapsed_min"] = round((time.time() - t_start) / 60, 2)
    wjson(outp, rec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
