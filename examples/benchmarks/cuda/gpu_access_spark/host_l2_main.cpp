#include "host_l2_benchmark.hpp"

#ifdef __UMSH_BACKEND_CUDA

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include <sys/mman.h>

#include <absl/flags/flag.h>
#include <absl/flags/parse.h>
#include <absl/log/initialize.h>

#include <common/abseil_wrapper.hpp>

#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error: %s at %s:%d\n",                       \
                    cudaGetErrorString(err__), __FILE__, __LINE__);            \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

ABSL_FLAG(std::string, memory_type, "all", "all, pageable, pinned, or registered");
ABSL_FLAG(std::string, sizes_bytes, "", "Comma-separated working-set sizes; default is an L2-relative sweep");
ABSL_FLAG(std::string, csv_out, "", "Optional CSV output path");
ABSL_FLAG(int32_t, device, 0, "CUDA device index");
ABSL_FLAG(int32_t, samples, 3, "Samples per memory type and working-set size");
ABSL_FLAG(int32_t, warmup_rounds, 1, "Untimed full pointer-chain traversals per sample");
ABSL_FLAG(int32_t, measure_rounds, 2, "Timed full pointer-chain traversals per sample");
ABSL_FLAG(uint64_t, min_accesses, 262144, "Minimum timed dependent loads per sample");
ABSL_FLAG(uint64_t, seed, 0x5eed1234ULL, "Random pointer-chain seed");
ABSL_FLAG(bool, probe_only, false, "Print device capabilities and exit");

enum class MemoryType {
    Pageable,
    Pinned,
    Registered,
};

struct HostBuffer {
    void *host_ptr = nullptr;
    void *device_ptr = nullptr;
    size_t size = 0;
    MemoryType type = MemoryType::Pageable;
};

static const char *memory_type_name(MemoryType type)
{
    switch (type) {
    case MemoryType::Pageable:
        return "pageable";
    case MemoryType::Pinned:
        return "pinned";
    case MemoryType::Registered:
        return "registered";
    }
    return "unknown";
}

static const char *allocator_name(MemoryType type)
{
    switch (type) {
    case MemoryType::Pageable:
        return "mmap";
    case MemoryType::Pinned:
        return "cudaMallocHost";
    case MemoryType::Registered:
        return "mmap+cudaHostRegister";
    }
    return "unknown";
}

static std::vector<MemoryType> parse_memory_types(const std::string &value)
{
    if (value == "all")
        return {MemoryType::Pageable, MemoryType::Pinned, MemoryType::Registered};
    if (value == "pageable")
        return {MemoryType::Pageable};
    if (value == "pinned")
        return {MemoryType::Pinned};
    if (value == "registered")
        return {MemoryType::Registered};

    fprintf(stderr, "--memory_type must be all, pageable, pinned, or registered\n");
    std::exit(EXIT_FAILURE);
}

static size_t round_to_sector(size_t value)
{
    return std::max(CUDA_GPU_HOST_L2_SECTOR_BYTES,
                    value - value % CUDA_GPU_HOST_L2_SECTOR_BYTES);
}

static std::vector<size_t> default_sizes(size_t l2_size)
{
    std::vector<size_t> sizes = {
        4 * 1024,
        64 * 1024,
        1024 * 1024,
        4 * 1024 * 1024,
    };

    for (size_t numerator : {1ull, 2ull, 3ull, 4ull, 5ull, 6ull, 8ull, 16ull})
        sizes.push_back(round_to_sector(l2_size * numerator / 4));

    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

static std::vector<size_t> parse_sizes(const std::string &value, size_t l2_size)
{
    if (value.empty())
        return default_sizes(l2_size);

    std::vector<size_t> sizes;
    size_t begin = 0;
    while (begin < value.size()) {
        size_t end = value.find(',', begin);
        std::string token = value.substr(begin, end == std::string::npos ? end : end - begin);
        char *parse_end = nullptr;
        errno = 0;
        unsigned long long parsed = std::strtoull(token.c_str(), &parse_end, 0);
        if (errno != 0 || parse_end == token.c_str() || *parse_end != '\0' ||
            parsed < CUDA_GPU_HOST_L2_SECTOR_BYTES ||
            parsed % CUDA_GPU_HOST_L2_SECTOR_BYTES != 0) {
            fprintf(stderr, "invalid --sizes_bytes entry '%s'; sizes must be multiples of %zu\n",
                    token.c_str(), CUDA_GPU_HOST_L2_SECTOR_BYTES);
            std::exit(EXIT_FAILURE);
        }
        sizes.push_back(static_cast<size_t>(parsed));
        if (end == std::string::npos)
            break;
        begin = end + 1;
    }

    std::sort(sizes.begin(), sizes.end());
    sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
    return sizes;
}

static void *mmap_buffer(size_t size)
{
    void *ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        perror("mmap");
        std::exit(EXIT_FAILURE);
    }
    return ptr;
}

static HostBuffer allocate_buffer(MemoryType type, size_t size)
{
    HostBuffer buffer = {.size = size, .type = type};

    switch (type) {
    case MemoryType::Pageable:
        buffer.host_ptr = mmap_buffer(size);
        buffer.device_ptr = buffer.host_ptr;
        break;
    case MemoryType::Pinned:
        CHECK_CUDA(cudaMallocHost(&buffer.host_ptr, size));
        CHECK_CUDA(cudaHostGetDevicePointer(&buffer.device_ptr, buffer.host_ptr, 0));
        break;
    case MemoryType::Registered:
        buffer.host_ptr = mmap_buffer(size);
        CHECK_CUDA(cudaHostRegister(buffer.host_ptr, size, cudaHostRegisterMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&buffer.device_ptr, buffer.host_ptr, 0));
        break;
    }
    return buffer;
}

static void release_buffer(const HostBuffer &buffer)
{
    switch (buffer.type) {
    case MemoryType::Pageable:
        if (munmap(buffer.host_ptr, buffer.size) != 0)
            perror("munmap");
        break;
    case MemoryType::Pinned:
        CHECK_CUDA(cudaFreeHost(buffer.host_ptr));
        break;
    case MemoryType::Registered:
        CHECK_CUDA(cudaHostUnregister(buffer.host_ptr));
        if (munmap(buffer.host_ptr, buffer.size) != 0)
            perror("munmap");
        break;
    }
}

static unsigned int build_random_cycle(void *base,
                                       size_t working_set_bytes,
                                       uint64_t seed)
{
    size_t nodes = working_set_bytes / CUDA_GPU_HOST_L2_SECTOR_BYTES;
    if (nodes > static_cast<size_t>(UINT32_MAX)) {
        fprintf(stderr, "working set has too many pointer-chain nodes\n");
        std::exit(EXIT_FAILURE);
    }

    std::vector<unsigned int> order(nodes);
    std::iota(order.begin(), order.end(), 0u);
    std::mt19937_64 random(seed ^ working_set_bytes);
    std::shuffle(order.begin(), order.end(), random);

    char *bytes = static_cast<char *>(base);
    for (size_t i = 0; i < nodes; ++i) {
        unsigned int next = order[(i + 1) % nodes];
        std::memcpy(bytes + static_cast<size_t>(order[i]) * CUDA_GPU_HOST_L2_SECTOR_BYTES,
                    &next, sizeof(next));
    }
    return order.front();
}

static void print_device(const cudaDeviceProp &prop)
{
    printf("device_name=%s\n", prop.name);
    printf("compute_capability=%d.%d\n", prop.major, prop.minor);
    printf("l2_cache_bytes=%d\n", prop.l2CacheSize);
    printf("integrated=%d\n", prop.integrated);
    printf("unified_addressing=%d\n", prop.unifiedAddressing);
    printf("can_map_host_memory=%d\n", prop.canMapHostMemory);
    printf("pageable_memory_access=%d\n", prop.pageableMemoryAccess);
    printf("pageable_memory_access_uses_host_page_tables=%d\n",
           prop.pageableMemoryAccessUsesHostPageTables);
    printf("can_use_host_pointer_for_registered_mem=%d\n",
           prop.canUseHostPointerForRegisteredMem);
    printf("host_register_supported=%d\n", prop.hostRegisterSupported);
}

int main(int argc, char **argv)
{
    absl::ParseCommandLine(argc, argv);
    absl::InitializeLog();

    int device = absl::GetFlag(FLAGS_device);
    int samples = absl::GetFlag(FLAGS_samples);
    int warmup_rounds = absl::GetFlag(FLAGS_warmup_rounds);
    int measure_rounds = absl::GetFlag(FLAGS_measure_rounds);
    unsigned long long min_accesses = absl::GetFlag(FLAGS_min_accesses);
    uint64_t seed = absl::GetFlag(FLAGS_seed);

    if (samples <= 0 || warmup_rounds < 0 || measure_rounds <= 0 || min_accesses == 0) {
        fprintf(stderr, "samples and measure_rounds/min_accesses must be positive; warmup_rounds must be nonnegative\n");
        return EXIT_FAILURE;
    }

    CHECK_CUDA(cudaSetDeviceFlags(cudaDeviceMapHost));
    CHECK_CUDA(cudaSetDevice(device));
    cudaDeviceProp prop = {};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    print_device(prop);

    if (absl::GetFlag(FLAGS_probe_only))
        return 0;
    if (prop.l2CacheSize <= 0) {
        fprintf(stderr, "device did not report a usable L2 cache size\n");
        return EXIT_FAILURE;
    }

    std::vector<MemoryType> memory_types = parse_memory_types(absl::GetFlag(FLAGS_memory_type));
    if (std::find(memory_types.begin(), memory_types.end(), MemoryType::Pageable) != memory_types.end() &&
        (!prop.pageableMemoryAccess || !prop.pageableMemoryAccessUsesHostPageTables)) {
        fprintf(stderr,
                "pageable mode requires pageableMemoryAccess=1 and "
                "pageableMemoryAccessUsesHostPageTables=1; refusing to register the allocation implicitly\n");
        return EXIT_FAILURE;
    }
    if (std::find(memory_types.begin(), memory_types.end(), MemoryType::Registered) != memory_types.end() &&
        !prop.hostRegisterSupported) {
        fprintf(stderr, "registered mode is not supported by this device\n");
        return EXIT_FAILURE;
    }

    std::vector<size_t> sizes = parse_sizes(absl::GetFlag(FLAGS_sizes_bytes),
                                             static_cast<size_t>(prop.l2CacheSize));
    size_t max_size = sizes.back();

    FILE *csv = stdout;
    std::string csv_path = absl::GetFlag(FLAGS_csv_out);
    if (!csv_path.empty()) {
        csv = fopen(csv_path.c_str(), "w");
        if (csv == nullptr) {
            perror("fopen csv_out");
            return EXIT_FAILURE;
        }
    }

    fprintf(csv,
            "memory_type,allocator,working_set_bytes,l2_cache_bytes,nodes,sample,"
            "warmup_accesses,measured_accesses,cycles,cycles_per_access,"
            "elapsed_ns,ns_per_access,final_index\n");

    CudaGpuHostL2Timing *device_timing = nullptr;
    CHECK_CUDA(cudaMalloc(&device_timing, sizeof(*device_timing)));

    for (MemoryType type : memory_types) {
        HostBuffer buffer = allocate_buffer(type, max_size);
        fprintf(stderr, "memory_type=%s allocator=%s host_ptr=%p device_ptr=%p bytes=%zu\n",
                memory_type_name(type), allocator_name(type), buffer.host_ptr,
                buffer.device_ptr, buffer.size);

        for (size_t working_set_bytes : sizes) {
            unsigned int start_index = build_random_cycle(buffer.host_ptr, working_set_bytes, seed);
            unsigned long long nodes = working_set_bytes / CUDA_GPU_HOST_L2_SECTOR_BYTES;
            unsigned long long warmup_accesses = nodes * static_cast<unsigned long long>(warmup_rounds);
            unsigned long long measured_accesses = std::max(
                nodes * static_cast<unsigned long long>(measure_rounds), min_accesses);
            measured_accesses = ((measured_accesses + nodes - 1) / nodes) * nodes;

            for (int sample = 0; sample < samples; ++sample) {
                launch_cuda_gpu_host_l2_chase(buffer.device_ptr,
                                               CUDA_GPU_HOST_L2_SECTOR_BYTES,
                                               start_index,
                                               warmup_accesses,
                                               measured_accesses,
                                               device_timing);
                CHECK_CUDA(cudaPeekAtLastError());
                CudaGpuHostL2Timing timing = {};
                CHECK_CUDA(cudaMemcpy(&timing, device_timing, sizeof(timing), cudaMemcpyDeviceToHost));

                double cycles_per_access = static_cast<double>(timing.cycles) /
                                           static_cast<double>(measured_accesses);
                double ns_per_access = static_cast<double>(timing.elapsed_ns) /
                                       static_cast<double>(measured_accesses);
                fprintf(csv, "%s,%s,%zu,%d,%llu,%d,%llu,%llu,%llu,%.6f,%llu,%.6f,%u\n",
                        memory_type_name(type), allocator_name(type), working_set_bytes,
                        prop.l2CacheSize, nodes, sample, warmup_accesses, measured_accesses,
                        timing.cycles, cycles_per_access, timing.elapsed_ns, ns_per_access,
                        timing.final_index);
                fflush(csv);
            }
        }
        release_buffer(buffer);
    }

    CHECK_CUDA(cudaFree(device_timing));
    if (csv != stdout)
        fclose(csv);
    return 0;
}

#endif
