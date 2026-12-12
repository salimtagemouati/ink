// Isolated GPU experiment. No model state is moved to the GPU during training.
#include "run.hpp"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <iostream>
using namespace ink;

static const char *shader = R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void product(device const float *a [[buffer(0)]],
                    device const float *b [[buffer(1)]],
                    device float *c [[buffer(2)]],
                    constant uint2 &kn [[buffer(3)]],
                    uint2 g [[thread_position_in_grid]],
                    uint2 t [[thread_position_in_threadgroup]]) {
    // Benchmark shapes are exact multiples of 16.
    threadgroup float x[16][16], y[16][16];
    float sum=0;
    for(uint i=0;i<kn.x;i+=16){
        x[t.y][t.x]=a[g.y*kn.x+i+t.x];
        y[t.y][t.x]=b[(i+t.y)*kn.y+g.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<16;j++)sum+=x[t.y][j]*y[j][t.x];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    c[g.y*kn.y+g.x]=sum;
}
)metal";

int main() try {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        require(device != nil, "no Metal device");
        NSError *error = nil;
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                        options:nil
                                          error:&error];
        if (!lib)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        auto pipeline =
            [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"product"]
                                                  error:&error];
        if (!pipeline)
            throw std::runtime_error(error.localizedDescription.UTF8String);
        auto queue = [device newCommandQueue];
        std::cout << "device,m,k,n,blas_us,metal_sync_us,metal_batch16_us,max_abs\n";
        for (auto shape :
             std::vector<IDs>{{192, 64, 192}, {192, 64, 256}, {192, 64, 512}, {512, 512, 512}}) {
            int m = shape[0], k = shape[1], n = shape[2];
            Vec a(m * k), b(k * n), ref(m * n);
            Random rng{42};
            for (auto v : {&a, &b})
                for (auto &x : *v)
                    x = rng.uniform() - .5;
            auto ma = [device newBufferWithBytes:a.data()
                                          length:a.size() * 4
                                         options:MTLResourceStorageModeShared];
            auto mb = [device newBufferWithBytes:b.data()
                                          length:b.size() * 4
                                         options:MTLResourceStorageModeShared];
            auto mc = [device newBufferWithLength:ref.size() * 4
                                          options:MTLResourceStorageModeShared];
            auto gpu = [&](int repeats) {
                @autoreleasepool {
                    auto cmd = [queue commandBuffer];
                    auto enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipeline];
                    [enc setBuffer:ma offset:0 atIndex:0];
                    [enc setBuffer:mb offset:0 atIndex:1];
                    [enc setBuffer:mc offset:0 atIndex:2];
                    int kn[] = {k, n};
                    [enc setBytes:kn length:sizeof(kn) atIndex:3];
                    for (int i = 0; i < repeats; i++)
                        [enc dispatchThreads:MTLSizeMake(n, m, 1)
                            threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    require(cmd.status == MTLCommandBufferStatusCompleted, "Metal command failed");
                }
            };
            auto cpu = [&] {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, m, n, k, 1, a.data(), k,
                            b.data(), n, 0, ref.data(), n);
            };
            gpu(1);
            cpu();
            float worst = 0;
            for (int i = 0; i < m * n; i++) {
                float err = std::abs(ref[i] - static_cast<float *>(mc.contents)[i]);
                require(err < .0002f, "CPU/Metal mismatch");
                worst = std::max(worst, err);
            }
            auto time = [&](auto f, int count) {
                auto start = Clock::now();
                for (int i = 0; i < count; i++)
                    f();
                return elapsed(start) * 1e6 / count;
            };
            std::cout << device.name.UTF8String << "," << m << "," << k << "," << n << ","
                      << time(cpu, 150) << "," << time([&] { gpu(1); }, 60) << ","
                      << time([&] { gpu(16); }, 10) / 16 << "," << worst << "\n";
        }
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
