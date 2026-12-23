// colbench THREADS REPS: F16 / BF16 matmul with few columns, best time per shape and a checksum of the output bits
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
int main(int argc, char ** argv) {
    int nt = atoi(argv[1]), reps = atoi(argv[2]);
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    ((ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"))(be, nt);
    for (ggml_type t : { GGML_TYPE_F16, GGML_TYPE_BF16 }) for (int64_t K : { 640, 2560, 4096, 11520 }) for (int64_t M : { 64, 1024, 4096 }) {
        std::vector<float> f(K * M), x(K * 16);
        uint32_t s = 12345; auto rnd = [&] { s = s * 1664525u + 1013904223u; return (float) ((int32_t) s) * 4.6e-10f; };
        for (auto & v : f) v = rnd();
        for (auto & v : x) v = rnd();
        std::vector<uint8_t> w(ggml_row_size(t, K) * M);
        ggml_quantize_chunk(t, f.data(), w.data(), 0, M, K, nullptr);
        for (int64_t N : { 2, 3, 4, 5, 6, 7, 8, 9, 12, 16 }) {
            ggml_init_params ip = { 8 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
            ggml_context * c = ggml_init(ip);
            ggml_tensor * a = ggml_new_tensor_2d(c, t, K, M), * b = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, N), * y = ggml_mul_mat(c, a, b);
            ggml_cgraph * g = ggml_new_graph(c); ggml_build_forward_expand(g, y);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, be);
            ggml_backend_tensor_set(a, w.data(), 0, w.size()); ggml_backend_tensor_set(b, x.data(), 0, K * N * 4);
            double best = 1e9;
            for (int r = 0; r < reps; r++) {
                auto t0 = std::chrono::steady_clock::now(); ggml_backend_graph_compute(be, g);
                best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            std::vector<uint32_t> o(M * N); ggml_backend_tensor_get(y, o.data(), 0, M * N * 4);
            uint64_t h = 1469598103934665603ull; for (uint32_t u : o) h = (h ^ u) * 1099511628211ull;
            printf("C %s %d %d %d %.4f %016llx\n", ggml_type_name(t), (int) K, (int) M, (int) N, best, (unsigned long long) h); fflush(stdout);
            ggml_backend_buffer_free(buf); ggml_free(c);
        }
    }
}
