"""Adds call counters (printed at exit) to the Metal kernels of a sd.cpp tree. CI only. usage: count.py SRC FILE..."""
import sys
from pathlib import Path

C = '''#include <cstdio>
#include <map>
#include <mutex>
#include <string>
static void sd_ci_count(const std::string& name) {
    static std::mutex m;
    static auto* n = new std::map<std::string, long>();
    std::lock_guard<std::mutex> lock(m);
    if (n->empty())
        std::atexit([] { for (auto& kv : *n) std::fprintf(stderr, "CI_KERNEL %s %ld\\n", kv.first.c_str(), kv.second); });
    ++(*n)[name];
}

'''
for f in sys.argv[2:]:
    p = Path(sys.argv[1]) / f"src/core/metal/{f}.mm"; s = p.read_text()
    a = "namespace sd_metal_"; assert s.count(a) >= 1; s = s.replace(a, C + a, 1)
    name = f'"{f}"' if f != "rope" else 'e.count > 1 ? (e.count > 3 ? "rope_fused_cast" : "rope_fused") : "rope_plain"'
    a = "        return GGML_STATUS_SUCCESS;\n"; i = s.index(a, s.index("computeCommandEncoder")); s = s[:i] + f"        sd_ci_count({name});\n" + s[i:]
    if f == "rope":
        a = '        kernels->fused_16 = pipeline(@"sd_rms_norm_mul_rope_f16");\n'; assert s.count(a) == 1
        s = s.replace(a, a + '''        for (id<MTLComputePipelineState> q : {kernels->apply, kernels->fused, kernels->fused_16})
            std::fprintf(stderr, "CI_ROPE pipeline %s width %d\\n", q ? "ok" : "missing", q ? int(q.threadExecutionWidth) : 0);
        std::fprintf(stderr, "CI_ROPE device %s apple7 %d error %s\\n", metal.name.UTF8String, int([metal supportsFamily:MTLGPUFamilyApple7]), error ? error.description.UTF8String : "none");
''')
    p.write_text(s)
