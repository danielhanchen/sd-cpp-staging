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
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char ** argv) {
    int nt = atoi(argv[1]), reps = atoi(argv[2]);
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    ((ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"))(be, nt);
    typedef std::function<ggml_tensor *(ggml_context *)> F;
    std::vector<std::pair<std::string, F>> L;
    auto conv = [&](int64_t w, int64_t ci, int64_t co, int kn, ggml_type t) { L.push_back({ "conv" + std::to_string(kn) + "_" + ggml_type_name(t) + "_" + std::to_string(w) + "_" + std::to_string(ci) + "_" + std::to_string(co), [=](ggml_context * c) {
        return ggml_conv_2d_direct(c, ggml_new_tensor_4d(c, t, kn, kn, ci, co), ggml_new_tensor_4d(c, GGML_TYPE_F32, w, w, ci, 1), 1, 1, kn / 2, kn / 2, 1, 1); } }); };
    auto mm = [&](ggml_type t, int64_t k, int64_t n, int64_t m) { L.push_back({ std::string("mm_") + ggml_type_name(t) + "_" + std::to_string(k) + "_" + std::to_string(n) + "_" + std::to_string(m), [=](ggml_context * c) {
        return ggml_mul_mat(c, ggml_new_tensor_2d(c, t, k, n), ggml_new_tensor_2d(c, GGML_TYPE_F32, k, m)); } }); };
    ggml_type f16 = GGML_TYPE_F16;
    for (int64_t w : { 64, 512 }) L.push_back({ "im2col_" + std::to_string(w), [=](ggml_context * c) { int64_t ci = w == 64 ? 320 : 128;
        return ggml_im2col(c, ggml_new_tensor_4d(c, GGML_TYPE_F16, 3, 3, ci, ci), ggml_new_tensor_4d(c, GGML_TYPE_F32, w, w, ci, 1), 1, 1, 1, 1, 1, 1, true, GGML_TYPE_F16); } });
    mm(GGML_TYPE_F32, 1280, 1280, 1024); mm(GGML_TYPE_F32, 2880, 320, 4096);
    conv(64, 320, 320, 3, f16); conv(32, 640, 640, 3, f16); conv(16, 1280, 1280, 3, f16); conv(64, 960, 320, 3, f16); conv(64, 320, 320, 1, f16);
    conv(64, 512, 512, 3, f16); conv(256, 256, 256, 3, f16); conv(512, 128, 128, 3, f16); conv(512, 128, 3, 3, f16); conv(33, 13, 20, 3, f16); conv(64, 320, 320, 3, GGML_TYPE_F32);
    mm(f16, 320, 320, 4096); mm(f16, 2880, 320, 4096); mm(f16, 1280, 1280, 1024); mm(f16, 768, 320, 77); mm(f16, 2560, 640, 1024); mm(f16, 4096, 1024, 1797); mm(f16, 2048, 5472, 1797); mm(f16, 5472, 2048, 1797); mm(f16, 8192, 2048, 1797); mm(f16, 100, 64, 37); mm(GGML_TYPE_BF16, 2560, 2560, 512); mm(GGML_TYPE_BF16, 3072, 3072, 1100); mm(GGML_TYPE_Q8_0, 1280, 1280, 1024); mm(GGML_TYPE_Q3_K, 1280, 1280, 1024);
    auto un = [&](const char * n, std::vector<int64_t> d, std::function<ggml_tensor *(ggml_context *, ggml_tensor *)> f) { L.push_back({ n, [=](ggml_context * c) { return f(c, ggml_new_tensor_4d(c, GGML_TYPE_F32, d[0], d[1], d[2], 1)); } }); };
    un("group_norm_512", { 512, 512, 128 }, [](ggml_context * c, ggml_tensor * x) { return ggml_group_norm(c, x, 32, 1e-6f); });
    un("silu_512", { 512, 512, 128 }, [](ggml_context * c, ggml_tensor * x) { return ggml_silu(c, x); });
    un("gelu_4096", { 1280, 4096, 1 }, [](ggml_context * c, ggml_tensor * x) { return ggml_gelu(c, x); });
    un("softmax_4096", { 4096, 4096, 2 }, [](ggml_context * c, ggml_tensor * x) { return ggml_soft_max(c, x); });
    un("add_512", { 512, 512, 128 }, [](ggml_context * c, ggml_tensor * x) { return ggml_add(c, x, ggml_dup_tensor(c, x)); });
    un("mul_bcast_512", { 512, 512, 128 }, [](ggml_context * c, ggml_tensor * x) { return ggml_mul(c, x, ggml_new_tensor_4d(c, GGML_TYPE_F32, 1, 1, 128, 1)); });
    un("upscale_256", { 256, 256, 256 }, [](ggml_context * c, ggml_tensor * x) { return ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST); });
    un("fa_4096_8x40", { 40, 4096, 8 }, [](ggml_context * c, ggml_tensor * x) { return ggml_flash_attn_ext(c, x, ggml_dup_tensor(c, x), ggml_dup_tensor(c, x), nullptr, 1.f, 0.f, 0.f); });
    un("fa_vae_4096x512", { 512, 4096, 1 }, [](ggml_context * c, ggml_tensor * x) { return ggml_flash_attn_ext(c, x, ggml_dup_tensor(c, x), ggml_dup_tensor(c, x), nullptr, 1.f, 0.f, 0.f); });
    for (auto & [name, f] : L) {
        if (const char * o = getenv("OPB_ONLY")) if (name.find(o) == std::string::npos) continue;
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
