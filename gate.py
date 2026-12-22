# test only: let GGML_CPU_TILED_OVER_REPACK=1 work in cl.exe builds (default stays off there)
import sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text(encoding="utf-8")
a = "|| (defined(_MSC_VER) && !defined(__clang__)) || \\\n    !(defined(__x86_64__) || defined(__i386__))"
assert s.count(a) == 1
s = s.replace(a, "|| !(defined(__x86_64__) || defined(__i386__) || defined(_M_X64))")
b = "over_repack = env == NULL ? ggml_cpu_tiled_vendor_amd() : atoi(env) != 0;"
assert s.count(b) == 1
s = s.replace(b, "\n#if defined(_MSC_VER) && !defined(__clang__)\n        over_repack = env != NULL && atoi(env) != 0;\n#else\n        " + b + "\n#endif\n")
p.write_text(s, encoding="utf-8", newline="\n"); print("gate patched")
