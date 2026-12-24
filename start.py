"""Does Studio start its CUDA image engine on a PC with a CUDA torch and no llama.cpp? start.py main|fix"""
import os, subprocess, sys, tempfile, logging
from pathlib import Path
arm = sys.argv[1]; os.environ["UNSLOTH_STUDIO_HOME"] = tempfile.mkdtemp(prefix="home_"); os.environ["UNSLOTH_IS_PRESENT"] = "1"; tree = Path("tree").resolve(); os.chdir(tree / "studio/backend"); sys.path.insert(0, os.getcwd()); logging.basicConfig(level=logging.WARNING)
import torch
from core.inference import sd_cpp_backend as SB, sd_cpp_engine as SE
assert Path(SB.__file__).is_relative_to(tree); print("START", arm, sys.platform, "torch", torch.__version__, "llama.cpp:", SE._llama_server_binary(), "install arguments", SB._install_kwargs("cuda"), flush=True); assert SE._llama_server_binary() is None
inst = SB._installer_module(); path = inst.install(**SB._install_kwargs("cuda")); srv = next(p for p in Path(path).parent.rglob("sd-server*") if p.suffix in ("", ".exe")); print("START", arm, "installed", srv.parent.name, flush=True)
r = SB._probe_server_binary_runnable(str(srv)); print("START", arm, "extra folders", [d for d in SE.runtime_env(str(srv), {SE._lib_path_var(): ""})[SE._lib_path_var()].split(os.pathsep) if d][1:], flush=True)
p = subprocess.run([str(srv), "--help"], capture_output=True, text=True, errors="replace", env=SE.runtime_env(str(srv))); print("START", arm, "rc", hex(p.returncode & 0xffffffff), "help lines", len((p.stdout + p.stderr).splitlines()), "|", (p.stderr or p.stdout).strip().splitlines()[:1], flush=True)
print("RESULT", arm, "runnable" if r[0] else "NOT runnable", flush=True); want = arm == "fix"; sys.exit(0 if r[0] == want else 1)
