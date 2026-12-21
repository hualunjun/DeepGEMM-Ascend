#include <acl/acl.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

static void check(aclError status, const char* name) {
    if (status == ACL_SUCCESS) return;
    std::fprintf(stderr, "%s failed %d: %s\n", name, static_cast<int>(status), aclGetRecentErrMsg());
    throw std::runtime_error(name);
}
#define ACL_CHECK(x) check((x), #x)

template <class T> void* filled(size_t elements, T value) {
    std::vector<T> host(elements, value);
    void* device = nullptr;
    size_t size = elements * sizeof(T);
    ACL_CHECK(aclrtMalloc(&device, size, ACL_MEM_MALLOC_HUGE_FIRST));
    ACL_CHECK(aclrtMemcpy(device, size, host.data(), size, ACL_MEMCPY_HOST_TO_DEVICE));
    return device;
}
template <class T> size_t mismatches(void* device, size_t elements, T expected) {
    std::vector<T> result(elements);
    ACL_CHECK(aclrtMemcpy(result.data(), elements*sizeof(T), device, elements*sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST));
    size_t count=0;
    for (auto value : result) count += value != expected;
    return count;
}
struct KernelArgs {
    void *x, *qr, *wqb, *ww, *qr_scale, *wqb_scale, *sine, *cosine, *q, *q_scale, *w;
    uint32_t tokens;
    float softmax_scale;
};
static_assert(sizeof(KernelArgs) == 96 && offsetof(KernelArgs,tokens)==88);
int main(int argc, char** argv) {
    if (argc != 5) return 2;
    try {
        const size_t t = std::stoul(argv[3]);
        const uint32_t blocks=std::stoul(argv[4]);
        ACL_CHECK(aclInit(nullptr));
        ACL_CHECK(aclrtSetDevice(0));
        aclrtStream stream{};
        ACL_CHECK(aclrtCreateStream(&stream));
        // All weights are uniform, so ND and the physical NZ storage have identical bytes.
        KernelArgs args{
            filled<uint16_t>(t*5120,0x3f80), filled<uint8_t>(t*1280,0x38),
            filled<uint8_t>(4096*1280,0x38), filled<uint16_t>(32*5120,0x3f80),
            filled<uint8_t>(t*40,127), filled<uint8_t>(4096*40,127),
            filled<float>(t*64,0.f), filled<float>(t*64,1.f),
            filled<uint8_t>(t*32*64,0xa5), filled<uint8_t>(t*32*4,0xa5),
            filled<float>(t*32,-123.f), uint32_t(t), 0.03125f
        };
        aclrtBinHandle binary{};
        aclrtFuncHandle kernel{};
        ACL_CHECK(aclrtBinaryLoadFromFile(argv[1],nullptr,&binary));
        ACL_CHECK(aclrtBinaryGetFunction(binary,argv[2],&kernel));
        // Match the target's 96-byte launch ABI. Padded copies match the 950DT
        // simulator example's host-argument staging, without changing any argument.
        alignas(512) std::array<std::array<uint8_t,512>,8> slots{};
        for (auto& slot:slots) std::memcpy(slot.data(),&args,sizeof(args));
        std::printf("launch t=%zu blocks=%u arg_bytes=%zu\n",t,blocks,sizeof(args)); std::fflush(stdout);
        ACL_CHECK(aclrtLaunchKernelWithHostArgs(kernel,blocks,stream,nullptr,slots.data(),sizeof(slots),nullptr,0));
        ACL_CHECK(aclrtSynchronizeStream(stream));
        // Each projection accumulates 1280, with group scale 256. RNE maps
        // 5 to the even FP4 code 6. The W output is 5120 * 1/32 = 160.
        auto q_bad=mismatches<uint8_t>(args.q,t*2048,0x66);
        auto sf_bad=mismatches<uint8_t>(args.q_scale,t*128,135);
        auto w_bad=mismatches<float>(args.w,t*32,160.f);
        std::printf("OUTPUT t=%zu q_total=%zu q_bad=%zu sf_total=%zu sf_bad=%zu w_total=%zu w_bad=%zu\n",
                    t,t*2048,q_bad,t*128,sf_bad,t*32,w_bad);std::fflush(stdout);
        ACL_CHECK(aclrtBinaryUnLoad(binary));
        ACL_CHECK(aclrtDestroyStream(stream));
        ACL_CHECK(aclrtResetDevice(0));
        ACL_CHECK(aclFinalize());
        return (q_bad||sf_bad||w_bad)?3:0;
    } catch(const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what()); return 1;
    }
}
