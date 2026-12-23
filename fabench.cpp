// opbench THREADS REPS: best time and output hash of the CPU ops an SD1.5 UNet, a VAE and an F16 / BF16 encoder run (real shapes)
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <algorithm>
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    int nt = atoi(argv[1]), reps = atoi(argv[2]);
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    ((ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"))(be, nt);
    typedef std::function<ggml_tensor *(ggml_context *)> F;
    std::vector<std::pair<std::string, F>> L;
    // flash attention: queries, keys, head size, heads
    for (auto d : std::vector<std::vector<int64_t>>{ { 4096, 4096, 40, 8 }, { 4096, 4096, 64, 8 }, { 4096, 4096, 80, 8 }, { 4096, 4096, 128, 8 }, { 1024, 1024, 40, 8 }, { 1024, 1024, 64, 8 }, { 4096, 77, 40, 8 }, { 1024, 1024, 80, 8 }, { 1024, 77, 80, 8 }, { 256, 256, 160, 8 }, { 4096, 4096, 512, 1 }, { 1024, 1024, 128, 8 }, { 1000, 333, 64, 5 }, { 333, 1000, 72, 3 }, { 129, 65, 17, 2 } })
        L.push_back({ "fa_" + std::to_string(d[0]) + "_" + std::to_string(d[1]) + "_" + std::to_string(d[2]) + "x" + std::to_string(d[3]), [=](ggml_context * c) {
            return ggml_flash_attn_ext(c, ggml_new_tensor_4d(c, GGML_TYPE_F32, d[2], d[0], d[3], 1), ggml_new_tensor_4d(c, GGML_TYPE_F32, d[2], d[1], d[3], 1), ggml_new_tensor_4d(c, GGML_TYPE_F32, d[2], d[1], d[3], 1), nullptr, 1.f, 0.f, 0.f); } });
    for (auto & [name, f] : L) {
        ggml_context * ctx = ggml_init({ 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true });
        ggml_tensor * y = f(ctx); ggml_cgraph * g = ggml_new_graph(ctx); ggml_build_forward_expand(g, y);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, be);
        std::mt19937 rng(42); std::normal_distribution<float> nd(0, 1);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (t->op != GGML_OP_NONE || t->view_src) continue;
            const int64_t ne = ggml_nelements(t); std::vector<float> v(ne), base(65537); for (auto & x : base) x = nd(rng); for (int64_t i = 0; i < ne; i++) v[i] = base[(i * 7 + i / 65537) % 65537];
            std::vector<uint8_t> q(ggml_nbytes(t));
            if (t->type == GGML_TYPE_F32) memcpy(q.data(), v.data(), q.size()); else ggml_quantize_chunk(t->type, v.data(), q.data(), 0, ne / t->ne[0], t->ne[0], nullptr);
            ggml_backend_tensor_set(t, q.data(), 0, q.size());
        }
        double best = 1e9; for (int r = 0; r < reps; r++) { double t0 = now(); ggml_backend_graph_compute(be, g); best = std::min(best, now() - t0); }
        std::vector<uint32_t> o((ggml_nbytes(y) + 3) / 4); ggml_backend_tensor_get(y, o.data(), 0, ggml_nbytes(y)); uint64_t h = 1469598103934665603ull; for (uint32_t u : o) h = (h ^ u) * 1099511628211ull;
        printf("OP %s %.3f %016llx\n", name.c_str(), best * 1e3, (unsigned long long) h); fflush(stdout);
        ggml_backend_buffer_free(b); ggml_free(ctx);
    }
}
