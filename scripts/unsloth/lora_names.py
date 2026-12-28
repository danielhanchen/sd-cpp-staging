"""Names of a kohya style Z-Image LoRA as the engine reads them; a second copy holds 32-bit floats."""
import json, re, struct, sys
src, out, out32 = sys.argv[1:]
f = open(src, "rb"); n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); head.pop("__metadata__", None); base = 8 + n
def name(k):
    k, tail = k.split(".", 1); k = k.removeprefix("lora_unet__")
    k = re.sub(r"^(context_refiner|noise_refiner|layers)_(\d+)_", r"\1.\2.", k)
    for a, b in (("attention_to_out_0", "attention.to_out.0"), ("attention_to_", "attention.to_"), ("feed_forward_w", "feed_forward.w"), ("adaLN_modulation_", "adaLN_modulation.")): k = k.replace(a, b)
    return "diffusion_model." + k + "." + tail
def write(path, wide):
    new, at, parts = {}, 0, []
    for k, v in head.items():
        a, b = v["data_offsets"]; size = (b - a) * (2 if wide else 1); assert v["dtype"] == "BF16"
        new[name(k)] = {"dtype": "F32" if wide else "BF16", "shape": v["shape"], "data_offsets": [at, at + size]}; at += size; parts.append((a, b))
    h = json.dumps(new).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as o:
        o.write(struct.pack("<Q", len(h)) + h)
        for a, b in parts:
            f.seek(base + a); d = f.read(b - a)
            if wide:
                w = bytearray(2 * len(d)); w[2::4] = d[0::2]; w[3::4] = d[1::2]; d = bytes(w)
            o.write(d)
    print(path, len(new), list(new)[:3], sorted({re.sub(r"\d+", "N", x) for x in new})[:40])
write(out, False); write(out32, True)
