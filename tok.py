# ids and weights of the fork against the Hugging Face tokenizer on the text as typed.  tok.py BEFORE_EXE AFTER_EXE
import os, subprocess, sys, tempfile
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer
T = Tokenizer.from_file(hf_hub_download("Qwen/Qwen3-4B", "tokenizer.json", local_dir="tokq"))
SAME = {"plain": "a red fox in the snow, 35mm photo", "time": "a clock at 12:30", "cjk": "一只红色的狐狸, 雪地", "quotes": 'a sign that says "Open Late"', "word": "DAYBREAK over the sea", "lines": "a fox\nin the snow\t, at dawn", "backslash": r"C:\new, a \n b", "empty": " ", "end": "ends in a backslash \\"}
ESC = {r"a \(red\) fox": "a (red) fox", r"a \[red\] fox": "a [red] fox", r"C:\new\(1\)": r"C:\new(1)", r"clock \(showing 10:30\)": "clock (showing 10:30)"}
CHANGED = {"card": "Neon lamp (⚡️), bright glow. Silhouetted tiered pagoda (西安大雁塔), blurred lights.", "clock": "a train station clock (showing 10:30), morning light", "ratio": "a wide cinematic photo (16:9) of a lighthouse",
           "score": "a scoreboard (home 3: 2) in the rain", "break": "a cafe sign that says COFFEE BREAK in neon letters", "json": '{"scene": "desk", "colors": ["red", "teal"], "camera": {"lens": "35mm"}}', "shot": "[close-up] a watchmaker at work",
           "weight": "a (red:1.4) fox", "open": "a smile :( and (half open", "slashes": r"a \\ b"}
want = {**{p: p for p in SAME.values()}, **ESC, **{p: p for p in CHANGED.values()}}; P = list(want)
d = tempfile.mkdtemp(); files = []
for i, p in enumerate(P):
    f = os.path.join(d, f"{i}.txt"); open(f, "wb").write(p.encode()); files.append(f)
def run(exe, **env):
    e = {k: v for k, v in os.environ.items() if k != "SD_LLM_PROMPT_WEIGHTS"}
    out = subprocess.run([exe, *files], check=True, capture_output=True, env={**e, **env}).stdout.decode()
    r = {}
    for line in out.splitlines():
        if line.count("\t") == 2:
            m, i, ids = line.split("\t"); r[m, P[int(i)]] = [(int(a), float(b)) for a, b in (t.split("@") for t in ids.split())]
    assert len(r) == 20 * len(P), (len(r), 20 * len(P)); return r
def ref(m, p):
    ids = T.encode(f"<|im_start|>user\n{want[p]}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False).ids
    if m == "flux.3-klein": ids += [151643] * (-len(ids) % 80)
    return [(i, 1.0) for i in ids]
b, a, sw = run(sys.argv[1]), run(sys.argv[2]), run(sys.argv[2], SD_LLM_PROMPT_WEIGHTS="1")
models = sorted({m for m, _ in a}); fail = 0
# LongCat spells text in quotes letter by letter, as its reference does: compare its quoted prompts with master only.
skip = {("longcat", p) for p in P if '"' in p or "'" in p}
for name, group in (("must change", list(CHANGED.values())), ("must stay", list(SAME.values())), ("escaped", list(ESC))):
    for p in group:
        rb = sum(b[m, p] == ref(m, p) for m in models if (m, p) not in skip); ra = sum(a[m, p] == ref(m, p) for m in models if (m, p) not in skip); n = sum((m, p) not in skip for m in models)
        eq = sum(a[m, p] == b[m, p] for m in models)
        ok = ra == n and (rb == 0 if name == "must change" else (rb == n and eq == len(models))); fail += not ok
        print("Z TOK", "ok  " if ok else "FAIL", f"{name:12} before {rb:2}/{n} after {ra:2}/{n} as typed | {p[:60]!r} before weights {sorted({w for _, w in b['z-image', p]})}")
print("Z TOK switch=1 equals before:", sw == b); fail += sw != b
print("Z TOK VERDICT", "PASS" if not fail else f"FAIL {fail}"); sys.exit(bool(fail))
