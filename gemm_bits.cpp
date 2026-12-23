#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ggml-impl.h"
#include "simd-gemm.h"
int main(){ std::mt19937 g(1); std::normal_distribution<float> d; unsigned long long h=1469598103934665603ull;
 for(int M:{64,63,5,1}) for(int N=1;N<=200;N++) { int K=64; std::vector<float> A(M*K),B(K*N),C(M*N); for(auto&x:A)x=d(g); for(auto&x:B)x=d(g); for(auto&x:C)x=d(g); simd_gemm(C.data(),A.data(),B.data(),M,K,N); for(float x:C){unsigned u;memcpy(&u,&x,4);h=(h^u)*1099511628211ull;} }
 printf("bits %016llx |",h);
 puts(""); }
