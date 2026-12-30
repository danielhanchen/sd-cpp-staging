"""rel.py OUT WORK OLD_REF NEW_REF: installs two versions of Unsloth Studio (without PyTorch) beside each other and uses them in turn: old, new, new, old. No admin rights, everything below WORK."""
import json, os, subprocess, sys
from pathlib import Path
O, W, OLD, NEW = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], sys.argv[4]; H = Path(__file__).resolve().parent; O.mkdir(parents=True, exist_ok=True); W.mkdir(parents=True, exist_ok=True); REF = {"old": OLD, "new": NEW}
def one(tree, do, n): return subprocess.run([sys.executable, "-u", str(H / "rel_one.py"), str(O), str(W), tree, REF[tree], do, str(n)]).returncode
rc = {}
for t in ("old", "new"):
    if not (O / f"install_{t}_0.json").exists(): rc[t] = one(t, "install", 0)
if any(rc.values()): print("VERDICT TEST ERROR an installer failed", rc, "\nDONE exit 2", flush=True); sys.exit(2)
for t, n in (("old", 1), ("new", 1), ("new", 2), ("old", 2)): rc[f"{t}{n}"] = one(t, "pass", n)
D = {(t, n): json.loads(p.read_text()) if (p := O / f"pass_{t}_{n}.json").exists() else {"steps": {}, "test error": "no result"} for t in ("old", "new") for n in (1, 2)}; bad, worse = [], []
print("\nTABLE | step | old 1 | old 2 | new 1 | new 2 | verdict |")
for s in dict.fromkeys(k for d in D.values() for k in d["steps"]):
    x = {k: d["steps"].get(s, {}) for k, d in D.items()}; v = {k: y.get("s") for k, y in x.items()}; word = "ok"
    left = s.startswith("video") and (O / "clip_slow.txt").exists()
    if s.endswith("load after the chat model") and not any(x["new", n] for n in (1, 2)): word = "not needed: both models stayed loaded"
    elif any(x["new", n].get("error") or not x["new", n] for n in ((1,) if left else (1, 2))): word = "NEW FAILS"; bad.append(s)
    elif left: word = "one round only, more than 12 minutes" + ("" if not v["old", 1] else f", new / old {v['new', 1] / v['old', 1]:.2f}")
    elif all(v["old", n] is not None and v["new", n] > 1.05 * v["old", n] and v["new", n] - v["old", n] > 0.1 for n in (1, 2)): word = "SLOWER"; worse.append(s)
    elif any(v["old", n] is None for n in (1, 2)): word = "only new"
    print("TABLE |", s, "|", " | ".join(str(v[k]) if v[k] is not None else str(x[k].get("error") or "-")[:90] for k in (("old", 1), ("old", 2), ("new", 1), ("new", 2))), "|", word, "|")
for s in dict.fromkeys(k for d in D.values() for k in d["steps"]):
    px = {f"{t}{n}": D[t, n]["steps"].get(s, {}).get("pixels") for t, n in D}
    if any(px.values()): print("PIXELS |", s, "|", "same in all four" if len(set(px.values())) == 1 else px)
err = {f"{t}{n}": len(d.get("log errors") or []) for (t, n), d in D.items()}; te = {f"{t}{n}": d.get("test error") for (t, n), d in D.items() if d.get("test error")}
print("LOG ERRORS", err, "| TEST ERRORS", te, flush=True); fail = bool(bad or worse or te or err["new1"] or err["new2"])
print("VERDICT", "LOOK" if fail else "PASS", "| new fails:", bad, "| slower on both passes:", worse, "\nDONE exit", int(fail), flush=True); sys.exit(int(fail))
