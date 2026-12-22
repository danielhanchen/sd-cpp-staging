// mul_mat micro-benchmark + accuracy vs an fp64 reference on the ggml CPU backend.
// usage: mmbench <threads> <reps> <type: f16|bf16|q8_0|q6_K|q5_K|q4_K|f32> K N M
//   weight W: N rows x K (stored as <type>), activation X: M tokens x K (f32), Y = W X: M x N.
// Prints best time and the error of Y against fp64 sum_k dequant(W)[n,k] * X[m,k]:
// max abs, rms, and max relative error over outputs with |ref| > 1e-3 * rms(ref).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: mmbench threads reps type K N M\n"); return 1; }
    int nt = atoi(argv[1]), reps = atoi(argv[2]);
    std::string ts = argv[3];
    int64_t K = atoll(argv[4]), N = atoll(argv[5]), M = atoll(argv[6]);
    ggml_type t = ts == "f16" ? GGML_TYPE_F16 : ts == "bf16" ? GGML_TYPE_BF16 : ts == "q8_0" ? GGML_TYPE_Q8_0
                : ts == "q6_K" ? GGML_TYPE_Q6_K : ts == "q5_K" ? GGML_TYPE_Q5_K : ts == "q4_K" ? GGML_TYPE_Q4_K : ts == "q2_K" ? GGML_TYPE_Q2_K : GGML_TYPE_F32;
    ggml_backend_load_all();
    ggml_backend_t be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(be));
    auto set_nt = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    set_nt(be, nt);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> wf((size_t) N * K), xf((size_t) M * K);
    for (auto& v : wf) v = nd(rng) / sqrtf((float) K);
    for (auto& v : xf) v = nd(rng);
    // A few outlier channels, as diffusion activations have.
    for (int64_t m = 0; m < M; m++) for (int64_t k = 0; k < K; k += 97) xf[m * K + k] *= 8.f;

    // Quantize W to <type> and dequantize it back for the reference.
    std::vector<uint8_t> wq(ggml_row_size(t, K) * N);
    std::vector<float> wd((size_t) N * K);
    if (t == GGML_TYPE_F32) { memcpy(wq.data(), wf.data(), wq.size()); wd = wf; }
    else {
        ggml_quantize_chunk(t, wf.data(), wq.data(), 0, N, K, nullptr);
        const auto* tr = ggml_get_type_traits(t);
        for (int64_t n = 0; n < N; n++) tr->to_float(wq.data() + n * ggml_row_size(t, K), wd.data() + n * K, K);
    }

    ggml_init_params ip = {16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true};
    ggml_context* ctx = ggml_init(ip);
    ggml_tensor* w = ggml_new_tensor_2d(ctx, t, K, N);
    ggml_tensor* x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor* y = ggml_mul_mat(ctx, w, x);
    ggml_cgraph* gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    // weight in the CPU repack buffer type, as sd.cpp places matmul weights
    ggml_backend_buffer_t rb = nullptr;
    fprintf(stderr, "backend %s dev %s\n", ggml_backend_name(be), ggml_backend_dev_description(ggml_backend_get_device(be)));
    auto extra = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    for (ggml_backend_buffer_type_t * b = extra ? extra(ggml_backend_get_device(be)) : nullptr; b && *b && !rb; b++) {
        if (getenv("MMB_PLAIN")) break;
        fprintf(stderr, "extra buft %s\n", ggml_backend_buft_name(*b));
        if (strcmp(ggml_backend_buft_name(*b), "CPU_REPACK") != 0) continue;
        rb = ggml_backend_buft_alloc_buffer(*b, ggml_backend_buft_get_alloc_size(*b, w) + 256);
        ggml_tallocr ta = ggml_tallocr_new(rb);
        ggml_tallocr_alloc(&ta, w);
        fprintf(stderr, "w type %s ne1 %lld extra %p\n", ggml_type_name(w->type), (long long) w->ne[1], w->extra);
        if (!w->extra) { ggml_backend_buffer_free(rb); rb = nullptr; w->buffer = nullptr; w->data = nullptr; break; }
    }
    printf("weight buffer %s\n", rb ? "CPU_REPACK" : "plain");
    ggml_backend_buffer_t wb = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(w, wq.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, xf.data(), 0, ggml_nbytes(x));
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        double t0 = now();
        ggml_backend_graph_compute(be, gf);
        best = std::min(best, now() - t0);
    }
    std::vector<float> yo((size_t) M * N);
    ggml_backend_tensor_get(y, yo.data(), 0, ggml_nbytes(y));

    double maxabs = 0, se = 0, sr = 0, maxrel = 0;
    std::vector<double> ref((size_t) M * N);
    if (!getenv("MMB_NOREF")) for (int64_t m = 0; m < M; m++)
        for (int64_t n = 0; n < N; n++) {
            double s = 0;
            const float* a = &wd[n * K]; const float* b = &xf[m * K];
            for (int64_t k = 0; k < K; k++) s += (double) a[k] * b[k];
            ref[m * N + n] = s;
            sr += s * s;
        }
    double rmsref = sqrt(sr / ref.size());
    for (size_t i = 0; i < ref.size(); i++) {
        double e = fabs((double) yo[i] - ref[i]);
        maxabs = std::max(maxabs, e);
        se += e * e;
        if (fabs(ref[i]) > 1e-3 * rmsref) maxrel = std::max(maxrel, e / fabs(ref[i]));
    }
    double flops = 2.0 * M * N * K;
    printf("type %s K %lld N %lld M %lld threads %d: best %.5f s (%.1f GFLOP/s) err max_abs %.4e rms %.4e rms_ref %.4e max_rel %.4e\n",
           ts.c_str(), (long long) K, (long long) N, (long long) M, nt, best, flops / best / 1e9, maxabs,
           sqrt(se / ref.size()), rmsref, maxrel);
    // Checksum of the raw output bits so two builds can be compared for bit identity.
    uint64_t h = 1469598103934665603ull;
    for (float v : yo) { uint32_t u; memcpy(&u, &v, 4); h = (h ^ u) * 1099511628211ull; }
    printf("bits %016llx\n", (unsigned long long) h);
    ggml_backend_buffer_free(wb);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}
