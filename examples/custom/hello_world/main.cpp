#include <umsh/common.hpp>
#include <umsh/log/log.hpp>
#include <common/abseil_wrapper.hpp>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>

#include <umsh/core/core.hpp>
#include <umsh/utils/error.hpp>

ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");

int main(int argc, char* argv[]) {
    // Parse command-line flags
    absl::ParseCommandLine(argc, argv);

    // Initialize abseil logging with UMSH configuration
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), 
                                 absl::GetFlag(FLAGS_alsologtostderr));

    // ========== ULOG Examples ==========
    ULOG(INFO) << "Hello World from UMSH with abseil logging!";

    // Print CPU/GPU detection info via macros
    ULOG(INFO) << "=== CPU/GPU Detection ===";

#ifdef __UMSH_CPU_INTEL
    ULOG(INFO) << "CPU: Intel";
#ifdef __UMSH_CPU_INTEL_ARL
    ULOG(INFO) << "  Model: Arrow Lake (ARL)";
#endif
#ifdef __UMSH_CPU_INTEL_LNL
    ULOG(INFO) << "  Model: Lunar Lake (LNL)";
#endif
#ifdef __UMSH_CPU_INTEL_RPL
    ULOG(INFO) << "  Model: Raptor Lake (RPL)";
#endif
#ifdef __UMSH_CPU_INTEL_MTL
    ULOG(INFO) << "  Model: Meteor Lake (MTL)";
#endif
#else
    ULOG(WARNING) << "CPU: Not Intel";
#endif

#ifdef __UMSH_GPU_INTEL_ARL
    ULOG(INFO) << "GPU: Intel Arc (Arrow Lake)";
#endif
#ifdef __UMSH_GPU_INTEL_LNL
    ULOG(INFO) << "GPU: Intel Arc (Lunar Lake)";
#endif
#ifdef __UMSH_GPU_INTEL_RPL
    ULOG(INFO) << "GPU: Intel Arc (Raptor Lake)";
#endif
#ifdef __UMSH_GPU_INTEL_MTL
    ULOG(INFO) << "GPU: Intel Arc (Meteor Lake)";
#endif

#ifdef __UMSH_GPU_CUDA
    ULOG(INFO) << "GPU: NVIDIA CUDA";
#endif

    if (
#ifdef __UMSH_GPU_INTEL_ARL
        false
#endif
#ifdef __UMSH_GPU_INTEL_LNL
        false
#endif
#ifdef __UMSH_GPU_INTEL_RPL
        false
#endif
#ifdef __UMSH_GPU_INTEL_MTL
        false
#endif
#ifdef __UMSH_GPU_CUDA
        false
#endif
    ) {
        // No GPU detected
    } else if (
#ifdef __UMSH_CPU_INTEL
        true
#else
        false
#endif
    ) {
        ULOG(INFO) << "=== Running on Intel CPU ===";
    }

    // ========== Unified Logging Examples (using ULOG) ==========
    ULOG(INFO) << "This message uses abseil logging";
    ULOG(WARNING) << "This is a warning using abseil";
    ULOG(ERROR) << "This is an error using abseil";
    
    // ========== UMSH Core Example ==========
    ULOG(INFO) << "=== UMSH Core Example ===";
    auto core = UMSH_CHECK(umsh::core::create_core());
    UMSH_CHECK(core->initialize(0));

    // CPU test
    size_t test_size = 1024 * 1024; // 1 MB
    const auto runtime_coherency =
        UMSH_CHECK(core->runtime_default_coherency());
    auto cpu_mem = UMSH_CHECK(core->bind(
        test_size,
        umsh::binding::BindOptions{
            .page_size = umsh::binding::PageSize::HugePage,
            .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
            .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
            .coherency = runtime_coherency,
        }
    ));
    ULOG(INFO) << "Allocated " << test_size << " bytes of CPU memory at " << cpu_mem.host_ptr;

    // Use the memory (e.g., write/read)
    memset(cpu_mem.host_ptr, 0xAB, cpu_mem.size);
    ULOG(INFO) << "Wrote to CPU memory";

    // Unbind (deallocate) the memory
    UMSH_CHECK(core->unbind(cpu_mem));
    ULOG(INFO) << "Successfully unbound CPU memory";

    // Clean shutdown
    umsh::tools::ShutdownAbslLogging();

    ULOG(INFO) << "Program completed successfully";
    
    return 0;
}
