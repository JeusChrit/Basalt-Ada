#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include <stdexcept>
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <random>
using namespace basalt::kernels;
using namespace basalt::kernels::cpu;
template <typename T> T *alloc(size_t n) {
    T *x;
    CHECK(cudaMallocManaged(&x, sizeof(T) * n) == cudaSuccess);
    return x;
}
int main(int argc, char **argv) {
    CHECK(argc == 3);
    auto offset = std::stoll(argv[2]);
    FILE *file = fopen(argv[1], "rb");
    CHECK(file);
    NativeFmt f;
    std::string err;
    CHECK(native_fmt(48, 48, 2048, 512, f, err));
    auto L = native_expert_layout(48, 48, 2048, 512);
    auto b = alloc<uint8_t>(f.bytes);
    auto ptr = alloc<unsigned long long>(1);
    *ptr = (unsigned long long)b;
    auto x = alloc<float>(2048 * 8);
    auto gpu = alloc<float>(2048 * 8);
    auto q = alloc<uint8_t>(4096 * 8);
    auto temp = alloc<uint8_t>(native_expert_scratch_bytes(L, 8));
    auto idx = alloc<int>(8);
    for (int j = 0; j < 8; ++j)
        idx[j] = j;
    auto start = alloc<int>(2);
    start[0] = 0;
    std::mt19937 rng(97);
    std::normal_distribution<float> normal;
    double worst = 0, absmax = 0;
    for (int k = 0; k < 64; ++k) {
        fseek(file, offset + size_t(k * 10239 / 63) * f.bytes, SEEK_SET);
        CHECK(fread(b, 1, f.bytes, file) == f.bytes);
        int n = k % 8 + 1;
        start[1] = n;
        for (int i = 0; i < 2048 * n; i++)
            x[i] = k == 0 ? 0 : normal(rng);
        native_expert_act_rows(f, x, n, q, nullptr);
        native_expert_grouped(L, ptr, start, idx + 1, idx, idx, 1, n, q, temp, gpu, nullptr);
        CHECK(cudaDeviceSynchronize() == cudaSuccess);
        uint8_t a[8][4096], h[8][1024];
        float ff[8][512], out[8][2048];
        const void *A[8];
        const void *H[8];
        float *F[8];
        float *O[8];
        for (int j = 0; j < n; j++) {
            A[j] = a[j];
            H[j] = h[j];
            F[j] = ff[j];
            O[j] = out[j];
            native_quant_act(f, x + 2048 * j, a[j]);
        }
        native_gu_rows(f, b, A, n, F, 0, 201);
        native_gu_rows(f, b, A, n, F, 201, 512);
        for (int j = 0; j < n; j++)
            native_quant_h(f, ff[j], h[j]);
        native_down_rows(f, b, H, n, O, 0, 2048);
        for (int j = 0; j < n; ++j) {
            double diff = 0, norm = 0;
            for (int i = 0; i < 2048; i++) {
                CHECK(std::isfinite(out[j][i]) && std::isfinite(gpu[2048 * j + i]));
                double d = out[j][i] - gpu[2048 * j + i];
                diff += d * d;
                norm += gpu[2048 * j + i] * gpu[2048 * j + i];
                absmax = std::max(absmax, std::abs(d));
            }
            worst = std::max(worst, sqrt(diff / (norm + 1e-25)));
        }
    }
    printf("64 experts, worst relative L2 %.8g max abs %.8g\n", worst, absmax);
    return worst > 0.005;
}
