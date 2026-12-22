// one start: asks sd.cpp's question (does CPU_REPACK take a Q4_K weight?) the way sd_cpu_repack_buffer_type_for does, prints time taken
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <initializer_list>
int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto get = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts");
    ggml_init_params ip = { 8 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_Q2_K }) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, t, 3072, 3072), * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, 64), * op = ggml_mul_mat(ctx, w, x);
        for (auto * b = get(dev); b && *b; b++) {
            if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK")) continue;
            ggml_backend_buffer_t probe = ggml_backend_buft_alloc_buffer(*b, 0);
            w->buffer = probe;
            auto t0 = std::chrono::steady_clock::now();
            bool rep = ggml_backend_dev_supports_op(dev, op);
            printf("START %s %s %.1f ms\n", ggml_type_name(t), rep ? "repack" : "tiled", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            w->buffer = nullptr; ggml_backend_buffer_free(probe);
        }
    }
}
