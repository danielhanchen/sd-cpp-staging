# test only: GGML_TEST_ZEN4_AVX512=1 lifts patch 0008's "AMD without AVX-VNNI gets the AVX2 variant" rule
import sys
from pathlib import Path
p = Path(sys.argv[1]); s = p.read_text(); a = "if (is.is_amd && !is.AVX_VNNI()) { return 0; }"; assert s.count(a) == 1
p.write_text("#include <cstdlib>\n" + s.replace(a, 'if (is.is_amd && !is.AVX_VNNI() && !std::getenv("GGML_TEST_ZEN4_AVX512")) { return 0; }')); print("gate patched")
