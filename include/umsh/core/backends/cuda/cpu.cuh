#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <cuda_runtime.h>
#include <cerrno>
#include <sys/mman.h>
#include <sys/stat.h>
#include <memory>
#include <cstring>
#include <expected>
#include <optional>
#include <stdexcept>
#include <mutex>
#include <string>
#include <unordered_map>
#include <sys/types.h>
#include <unistd.h>
#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <umsh/types.hpp>
#include <umsh/core/base.hpp>
#include <umsh/log/log.hpp>
#include <umsh/utils/alignment.hpp>
#include <umsh/utils/error.hpp>
#include <umsh/utils/cuda_external_override.hpp>
#include <umsh/utils/uc_mem.hpp>


namespace umsh::backends::cuda {

using namespace umsh::utils::uc_mem;

/**
 * @class CudaCore
 * @brief CUDA-specific implementation of the Core CRTP interface
 * 
 * Manages CUDA CPU-GPU unified memory binding using:
 * - UCMemoryManager for uncacheable memory regions
 * - CUDA Host Registration for pinning and mapping memory
 */
class CudaCore : public core::Core<CudaCore> {
private:
    using ptr = std::unique_ptr<CudaCore>;
    CudaCore() = default;

    UCMemoryManager::ptr m_uc_manager;
    
    // Feature flags
    bool m_feature_uc = false;
    bool m_is_initialized = false;
    int m_device_id = 0;

    using ExternalMappedMemoryManager =
        utils::cuda_external_override::ExternalMappedMemoryManager;
    std::mutex m_external_bindings_mutex;
    std::unordered_map<void*, ExternalMappedMemoryManager::ptr>
        m_external_bindings;

    static constexpr size_t KB = 1024;
    static constexpr size_t MB = 1024 * 1024;

    std::optional<size_t> get_aligned_size(size_t size,
                                           binding::PageSize page_size) {
        // CUDA often requires some alignment, keeping it safe with 2MB or 4KB
        switch (page_size) {
            case binding::PageSize::Default: {
                constexpr auto alignment = 4 * KB;
                return utils::checked_align_up(size, alignment);
            }
            case binding::PageSize::HugePage: {
                constexpr auto alignment = 2 * MB;
                return utils::checked_align_up(size, alignment);
            }
            case binding::PageSize::THP: {
                if (size >= 1 * MB) {
                    constexpr auto alignment = 2 * MB;
                    return utils::checked_align_up(size, alignment);
                } else {
                    constexpr auto alignment = 4 * KB;
                    return utils::checked_align_up(size, alignment);
                }
            }
        }
        return std::nullopt;
    }

    Result<void*> cpu_allocate_uc(size_t size) {
        if (!m_feature_uc || !m_uc_manager) {
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        auto res = m_uc_manager->alloc(size);
        if (!res) {
            ULOG(ERROR) << "UCMemoryManager allocation failed: " << res.error().message();
            return std::unexpected(res.error());
        }

        return *res;
    }

    Result<void> cpu_allocate(SharedMemory& mem) {
        if (mem.binding.effective.cpu_cache ==
            binding::CpuCachePolicy::WriteCombined) {
            // WriteCombined is implemented only by the CUDA ExternalHost
            // allocation path, not by the Core mmap/registration path.
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_supported));
        }
        // UC Memory
        if (mem.binding.effective.cpu_cache ==
            binding::CpuCachePolicy::Uncached) {
            // Uncached memory typically comes from a driver and might have specific alignment requirements
             mem.aligned_size = (mem.size + 2 * MB - 1) & ~(2 * MB - 1);
            auto res = cpu_allocate_uc(mem.aligned_size);
            if (!res) {
                return std::unexpected(res.error());
            }
            mem.host_ptr = *res;
            return {};
        }

        // WB Memory
        int flags = MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE;
        int prot = PROT_READ | PROT_WRITE;

        switch (mem.binding.effective.page_size) {
            case binding::PageSize::Default: {
                // 4K pages
                auto ptr = mmap(nullptr, mem.aligned_size, prot, flags, -1, 0);
                if (ptr == MAP_FAILED) {
                    std::error_code ec(errno, std::generic_category());
                    ULOG(ERROR) << "mmap failed for WB 4K pages: " << strerror(ec.value());
                    return std::unexpected(ec);
                }
                mem.host_ptr = ptr;
                return {};
            }
            case binding::PageSize::HugePage: {
                // 2M Hugepages
                 auto ptr = mmap(nullptr, mem.aligned_size, prot, flags | MAP_HUGETLB, -1, 0);
                if (ptr == MAP_FAILED) {
                    std::error_code ec(errno, std::generic_category());
                    ULOG(ERROR) << "mmap failed for WB 2M hugepages: " << strerror(ec.value());
                    return std::unexpected(ec);
                }
                mem.host_ptr = ptr;
                return {};
            }
            case binding::PageSize::THP: {
                // Transparent Huge Pages
                auto ptr = mmap(nullptr, mem.aligned_size, prot, flags, -1, 0);
                if (ptr == MAP_FAILED) {
                    std::error_code ec(errno, std::generic_category());
                    ULOG(ERROR) << "mmap failed for WB THP pages: " << strerror(ec.value());
                    return std::unexpected(ec);
                }
                if (mem.aligned_size >= 2 * MB) {
                    if (madvise(ptr, mem.aligned_size, MADV_HUGEPAGE) != 0) {
                        ULOG(WARNING) << "madvise for THP failed: " << strerror(errno);
                    }
                }
                mem.host_ptr = ptr;
                memset(ptr, 0, mem.aligned_size); // Touch pages
                return {};
            }
        }
        return std::unexpected(std::make_error_code(std::errc::invalid_argument));
    }

    Result<void> cpu_deallocate(SharedMemory& mem) {
        if (mem.binding.effective.cpu_cache ==
            binding::CpuCachePolicy::WriteCombined) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_supported));
        }
        if (mem.binding.effective.cpu_cache ==
            binding::CpuCachePolicy::Uncached) {
            if (m_feature_uc && m_uc_manager) {
                auto res = m_uc_manager->free(mem.host_ptr);
                if (!res) {
                    ULOG(ERROR) << "UCMemoryManager free failed: " << res.error().message();
                    return std::unexpected(res.error());
                }
                return {};
            } else {
                 ULOG(WARNING) << "Attempted to free UC memory but UCMemoryManager is unavailable";
                 return {};
            }
        }

        if (mem.host_ptr && mem.aligned_size > 0) {
            if (munmap(mem.host_ptr, mem.aligned_size) != 0) {
                std::error_code ec(errno, std::generic_category());
                ULOG(ERROR) << "munmap failed: " << strerror(ec.value());
                return std::unexpected(ec);
            }
        }
        return {};
    }

    Result<void> gpu_register(SharedMemory& mem) {
        // In CUDA, we register the host memory to make it accessible to the device.
        // cudaHostRegister converts the memory to "Pinned" memory.
        
        unsigned int flags = cudaHostRegisterDefault; // = cudaHostRegisterPortable on some systems, or 0.
        // If we want it mapped into device address space (UVA), we need cudaHostRegisterMapped
        flags = cudaHostRegisterMapped;

        cudaError_t err = cudaHostRegister(mem.host_ptr, mem.aligned_size, flags);
        if (err != cudaSuccess) {
             ULOG(ERROR) << "cudaHostRegister failed: " << cudaGetErrorString(err);
             return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        void* device_ptr = nullptr;
        err = cudaHostGetDevicePointer(&device_ptr, mem.host_ptr, 0); // flags=0 strictly required
        if (err != cudaSuccess) {
             ULOG(ERROR) << "cudaHostGetDevicePointer failed: " << cudaGetErrorString(err);
             const cudaError_t rollback_err = cudaHostUnregister(mem.host_ptr);
             if (rollback_err != cudaSuccess) {
                 ULOG(ERROR) << "cudaHostUnregister rollback also failed: "
                             << cudaGetErrorString(rollback_err);
             }
             return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        mem.device_ptr = device_ptr;
        return {};
    }

    Result<void> gpu_unregister(SharedMemory& mem) {
        UDLOG(INFO) << "cudaHostUnregister called for host_ptr=" << mem.host_ptr;
        if (!mem.host_ptr) {
             ULOG(ERROR) << "Attempted to unregister null host pointer";
             return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }
        
        cudaError_t err = cudaHostUnregister(mem.host_ptr);
        if (err != cudaSuccess) {
            ULOG(ERROR) << "cudaHostUnregister failed: " << cudaGetErrorString(err);
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }
        mem.device_ptr = nullptr;
        return {};
    }

    [[nodiscard]] bool supports_external_policy_device() const {
        if (!m_is_initialized) return false;
        cudaDeviceProp device_prop{};
        const cudaError_t error =
            cudaGetDeviceProperties(&device_prop, m_device_id);
        return error == cudaSuccess && device_prop.integrated != 0 &&
               device_prop.major == 12 && device_prop.minor == 1;
    }

    [[nodiscard]] static bool external_policy_interface_accessible() {
#if !defined(__aarch64__)
        return false;
#else
        constexpr const char* sysfs_root =
            "/sys/module/nvidia_uvm/parameters";
        constexpr const char* parameter_names[] = {
            "uvm_external_override_cached",
            "uvm_external_override_aperture",
            "uvm_external_override_length",
            "uvm_external_override_page_size",
            "uvm_external_override_va_start",
            "uvm_external_override_va_size",
            "uvm_external_override_host_start",
            "uvm_external_override_host_size",
            "uvm_external_override_host_length",
            "uvm_debug_external_map",
        };
        for (const char* name : parameter_names) {
            const std::string path = std::string(sysfs_root) + "/" + name;
            struct stat path_stat {};
            if (::lstat(path.c_str(), &path_stat) != 0 ||
                !S_ISREG(path_stat.st_mode) ||
                ::access(path.c_str(), W_OK) != 0) {
                return false;
            }
        }

        constexpr const char* lock_path =
            "/run/lock/umsh_cuda_external_override.lock";
        struct stat lock_stat {};
        if (::lstat(lock_path, &lock_stat) == 0) {
            return S_ISREG(lock_stat.st_mode) &&
                   ::access(lock_path, R_OK | W_OK) == 0;
        }
        if (errno != ENOENT) return false;
        return ::access("/run/lock", W_OK | X_OK) == 0;
#endif
    }

    [[nodiscard]] bool supports_binding_query(
        const binding::BindOptions& options,
        binding::BackingKind backing = binding::BackingKind::Unknown) const {
        if (!m_is_initialized) return false;
        if (options.gpu_cache == binding::GpuCachePolicy::RuntimeDefault) {
            const auto runtime_coherency = impl_runtime_default_coherency();
            return runtime_coherency &&
                   (options.coherency == binding::Coherency::RuntimeDefault ||
                    options.coherency == *runtime_coherency) &&
                   options.cpu_cache !=
                       binding::CpuCachePolicy::WriteCombined &&
                   (options.cpu_cache != binding::CpuCachePolicy::Uncached ||
                    m_feature_uc ||
                    backing == binding::BackingKind::ArmAttrMmap);
        }
        return supports_external_policy_device() &&
               external_policy_interface_accessible() &&
               options.page_size == binding::PageSize::Default &&
               (options.cpu_cache == binding::CpuCachePolicy::WriteBack ||
                options.cpu_cache ==
                    binding::CpuCachePolicy::WriteCombined) &&
               (options.coherency == binding::Coherency::OneWayCC ||
                options.coherency == binding::Coherency::TwoWayCC);
    }

    Result<SharedMemory> bind_external_policy(
        size_t size, const binding::BindOptions& options) {
        if (size == 0 || options.page_size != binding::PageSize::Default ||
            (options.cpu_cache != binding::CpuCachePolicy::WriteBack &&
             options.cpu_cache != binding::CpuCachePolicy::WriteCombined) ||
            (options.gpu_cache != binding::GpuCachePolicy::Cached &&
             options.gpu_cache != binding::GpuCachePolicy::Uncached) ||
            (options.coherency != binding::Coherency::OneWayCC &&
             options.coherency != binding::Coherency::TwoWayCC)) {
            return std::unexpected(make_error_code(Error::UnsupportedBinding));
        }

        if (!supports_external_policy_device() ||
            !external_policy_interface_accessible()) {
            ULOG(ERROR) << "Explicit NVIDIA PTE policy bind is validated only "
                           "for integrated GB10 compute capability 12.1 with "
                           "the writable patched-UVM override interface";
            return std::unexpected(make_error_code(Error::UnsupportedBinding));
        }

        auto manager_result = ExternalMappedMemoryManager::create();
        if (!manager_result) return std::unexpected(manager_result.error());
        auto manager = std::move(*manager_result);

        auto prepared = manager->begin_default_mapping_window();
        if (!prepared) return std::unexpected(prepared.error());

        const auto cache_mode =
            options.gpu_cache == binding::GpuCachePolicy::Cached
                ? utils::cuda_external_override::CacheMode::Cached
                : utils::cuda_external_override::CacheMode::Uncached;
        const auto aperture_mode =
            options.coherency == binding::Coherency::TwoWayCC
                ? utils::cuda_external_override::ApertureMode::SysCoherent
                : utils::cuda_external_override::ApertureMode::SysNonCoherent;
        auto allocation = manager->alloc(size, options.cpu_cache, cache_mode,
                                         aperture_mode);
        if (!allocation) return std::unexpected(allocation.error());

        // Spark's patched UVM establishes the external PTE synchronously in
        // cudaHostAlloc/GetDevicePointer. A GPU touch here would seed the data
        // cache and change the initial condition that correctness tests probe.
        auto finished = manager->finish_mapping_window();
        if (!finished) {
            (void)manager->free(allocation->host_ptr);
            return std::unexpected(finished.error());
        }

        void* const host_ptr = allocation->host_ptr;
        bool inserted = false;
        {
            std::scoped_lock lock(m_external_bindings_mutex);
            inserted = m_external_bindings
                           .try_emplace(host_ptr, std::move(manager))
                           .second;
        }
        if (!inserted) {
            (void)manager->free(allocation->host_ptr);
            return std::unexpected(
                std::make_error_code(std::errc::address_in_use));
        }

        return SharedMemory{
            .host_ptr = allocation->host_ptr,
            .device_ptr = allocation->device_ptr,
            .size = size,
            .aligned_size = allocation->aligned_size,
            .binding = {
                .requested = options,
                .effective = options,
                .backing = binding::BackingKind::CudaExternalHost,
                .verification = binding::BindingVerification::BackendContract,
                .same_backing = true,
            },
            .context = this,
        };
    }

public:
    template <policy::Direction Direction, policy::ReadPolicy Policy>
    static constexpr bool static_read_policy_possible =
        Direction == policy::Direction::CpuToGpu
            ? Policy == policy::ReadPolicy::Alone
            : Policy != policy::ReadPolicy::Bypass;

    template <policy::Direction Direction, policy::WritePolicy Policy>
    static constexpr bool static_write_policy_possible =
        Direction == policy::Direction::GpuToCpu
            ? Policy == policy::WritePolicy::Alone
            : Policy != policy::WritePolicy::Bypass;

    [[nodiscard]] static Result<ptr> create() {
        auto core = ptr(new CudaCore());

        // Create UCMemoryManager
        auto uc_mgr_result = UCMemoryManager::create();
        if (!uc_mgr_result) {
            ULOG(WARNING) << "Failed to create UCMemoryManager: " << uc_mgr_result.error().message() << ", UC memory features will be unavailable.";
            core->m_uc_manager = nullptr;
            core->m_feature_uc = false;
        } else {
            UDLOG(INFO) << "UCMemoryManager created successfully";
            core->m_uc_manager = std::move(*uc_mgr_result);
            core->m_feature_uc = true;
        }

        // Check CUDA availability
        cudaError_t err = cudaFree(0); // Initialize CUDA context
        if (err != cudaSuccess) {
             ULOG(WARNING) << "CUDA initialization failed or no device found: " << cudaGetErrorString(err);
             // We return the core anyway, but initialization will fail later if not fixed?
             // Or fail creation? IntelCore returns core but warns.
             // Impl_initialize will set context.
        }

        UDLOG(INFO) << "CudaCore factory created instance";
        return core;
    }

    [[nodiscard]] Result<void> impl_initialize(int device) {
        if (m_is_initialized) {
            return std::unexpected(std::make_error_code(std::errc::resource_unavailable_try_again));
        }

        UDLOG(INFO) << "CudaCore::impl_initialize called for device=" << device;
        
        cudaError_t err = cudaSetDevice(device);
        if (err != cudaSuccess) {
             ULOG(ERROR) << "cudaSetDevice failed: " << cudaGetErrorString(err);
             return std::unexpected(std::make_error_code(std::errc::no_such_device));
        }
        
        m_device_id = device;
        m_is_initialized = true;
        return {};
    }

    [[nodiscard]] Result<binding::Coherency>
    impl_runtime_default_coherency() const {
        if (!m_is_initialized) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_permitted));
        }
        cudaDeviceProp device_prop{};
        const cudaError_t error =
            cudaGetDeviceProperties(&device_prop, m_device_id);
        if (error != cudaSuccess) {
            return std::unexpected(
                std::make_error_code(std::errc::no_such_device));
        }
        const bool is_spark = device_prop.integrated != 0 &&
                              device_prop.major == 12 &&
                              device_prop.minor == 1;
        return is_spark ? binding::Coherency::TwoWayCC
                        : binding::Coherency::OneWayCC;
    }

    [[nodiscard]] policy::PolicyCapability impl_query_read_policy(
        const policy::CapabilityQuery& query,
        const policy::ReadOptions& options) const {
        using namespace policy;
        const bool explicit_pte_binding =
            query.binding.gpu_cache !=
            binding::GpuCachePolicy::RuntimeDefault;
        if (explicit_pte_binding && supports_external_policy_device() &&
            !external_policy_interface_accessible()) {
            return unsupported(
                UnsupportedCause::Binding,
                "the patched NVIDIA UVM override interface is missing or "
                "not writable by this process");
        }
        const auto finish = [&](PolicyCapability capability) {
            capability = mark_unvalidated_boundary(std::move(capability),
                                                   query.boundary);
            if (explicit_pte_binding) {
                capability = downgrade_to_experimental(
                    std::move(capability),
                    "the explicit NVIDIA PTE binding interface is available, "
                    "but its canonical policy matrix is not yet complete");
            }
            return capability;
        };
        if (!query.same_backing ||
            (query.backing != binding::BackingKind::Unknown &&
             query.backing != binding::BackingKind::CudaRegisteredHost &&
             query.backing != binding::BackingKind::CudaExternalHost &&
             query.backing != binding::BackingKind::ArmAttrMmap)) {
            return unsupported(
                UnsupportedCause::Binding,
                "canonical CUDA data transfer requires a same-backing host mapping");
        }
        if (!supports_binding_query(query.binding, query.backing)) {
            return unsupported(
                UnsupportedCause::Binding,
                "requested CUDA binding is unavailable on this device/runtime");
        }
        const bool gpu_reader = query.direction == Direction::CpuToGpu;

        if (options.policy == ReadPolicy::Alone) {
            return finish(select_implementation(
                supported(gpu_reader ? "cuda.gpu.read.alone"
                                     : "cuda.cpu.read.alone"),
                options.implementation, Mechanism::Native,
                Granularity::Fine));
        }

        if (options.policy == ReadPolicy::Bypass) {
            if (gpu_reader) {
                return unsupported(
                    UnsupportedCause::Policy,
                    "CUDA cache operators do not bypass the full GPU cache hierarchy");
            }
            return unsupported(
                UnsupportedCause::Implementation,
                "CPU Read-Bypass requires a registered DMA implementation; "
                "an Uncached binding with an ordinary load is Read-Alone");
        }

        if (gpu_reader) {
            return unsupported(
                UnsupportedCause::Policy,
                "no CUDA GPU cache-invalidate command is registered");
        }
#if defined(__aarch64__)
        return finish(select_implementation(
            supported("cuda.cpu.dc.civac.invalidate.fine",
                      "reader protocol must pre-clean before a device writer"),
            options.implementation, Mechanism::Instruction,
            Granularity::Fine));
#elif defined(__x86_64__)
        return finish(select_implementation(
            supported("cuda.cpu.clflush.invalidate.fine"),
            options.implementation, Mechanism::Instruction,
            Granularity::Fine));
#else
        return unsupported(UnsupportedCause::Implementation,
                           "host cache invalidate is unavailable");
#endif
    }

    [[nodiscard]] policy::PolicyCapability impl_query_write_policy(
        const policy::CapabilityQuery& query,
        const policy::WriteOptions& options) const {
        using namespace policy;
        const bool explicit_pte_binding =
            query.binding.gpu_cache !=
            binding::GpuCachePolicy::RuntimeDefault;
        if (explicit_pte_binding && supports_external_policy_device() &&
            !external_policy_interface_accessible()) {
            return unsupported(
                UnsupportedCause::Binding,
                "the patched NVIDIA UVM override interface is missing or "
                "not writable by this process");
        }
        const auto finish = [&](PolicyCapability capability) {
            capability = mark_unvalidated_boundary(std::move(capability),
                                                   query.boundary);
            if (explicit_pte_binding) {
                capability = downgrade_to_experimental(
                    std::move(capability),
                    "the explicit NVIDIA PTE binding interface is available, "
                    "but its canonical policy matrix is not yet complete");
            }
            return capability;
        };
        if (!query.same_backing ||
            (query.backing != binding::BackingKind::Unknown &&
             query.backing != binding::BackingKind::CudaRegisteredHost &&
             query.backing != binding::BackingKind::CudaExternalHost &&
             query.backing != binding::BackingKind::ArmAttrMmap)) {
            return unsupported(
                UnsupportedCause::Binding,
                "canonical CUDA data transfer requires a same-backing host mapping");
        }
        if (!supports_binding_query(query.binding, query.backing)) {
            return unsupported(
                UnsupportedCause::Binding,
                "requested CUDA binding is unavailable on this device/runtime");
        }
        const bool gpu_writer = query.direction == Direction::GpuToCpu;

        if (options.policy == WritePolicy::Alone) {
            return finish(select_implementation(
                supported(gpu_writer ? "cuda.gpu.write.alone"
                                     : "cuda.cpu.write.alone"),
                options.implementation, Mechanism::Native,
                Granularity::Fine));
        }

        if (options.policy == WritePolicy::Bypass) {
            if (gpu_writer) {
                return unsupported(
                    UnsupportedCause::Policy,
                    "CUDA cache operators do not bypass the full GPU cache hierarchy");
            }
            return unsupported(
                UnsupportedCause::Implementation,
                "CPU Write-Bypass requires a registered DMA implementation; "
                "an Uncached binding with an ordinary store is Write-Alone");
        }

        if (gpu_writer) {
            return unsupported(
                UnsupportedCause::Policy,
                "CUDA fences are ordering operations, not cache flush commands");
        }
#if defined(__aarch64__)
        return finish(select_implementation(
            supported("cuda.cpu.dc.cvac.flush.fine"),
            options.implementation, Mechanism::Instruction,
            Granularity::Fine));
#elif defined(__x86_64__)
        return finish(select_implementation(
            supported("cuda.cpu.clflush.flush.fine"),
            options.implementation, Mechanism::Instruction,
            Granularity::Fine));
#else
        return unsupported(UnsupportedCause::Implementation,
                           "host cache flush is unavailable");
#endif
    }

    [[nodiscard]] Result<SharedMemory> impl_bind(
        size_t size, const binding::BindOptions& options
    ) {
         if (!m_is_initialized) {
            ULOG(ERROR) << "CudaCore::impl_bind called before initialization";
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        if (options.gpu_cache != binding::GpuCachePolicy::RuntimeDefault) {
            return bind_external_policy(size, options);
        }

        const auto runtime_coherency_result = impl_runtime_default_coherency();
        if (!runtime_coherency_result || size == 0 ||
            options.cpu_cache == binding::CpuCachePolicy::WriteCombined ||
            (options.cpu_cache == binding::CpuCachePolicy::Uncached &&
             (!m_feature_uc || !m_uc_manager))) {
            return std::unexpected(make_error_code(Error::UnsupportedBinding));
        }
        if (options.coherency != binding::Coherency::RuntimeDefault &&
            options.coherency != *runtime_coherency_result) {
            return std::unexpected(make_error_code(Error::UnsupportedBinding));
        }

        UDLOG(INFO) << "CudaCore::impl_bind called with size=" << size;

        const auto aligned_size = get_aligned_size(size, options.page_size);
        if (!aligned_size) {
            ULOG(ERROR) << "Requested CUDA binding size overflows alignment";
            return std::unexpected(make_error_code(Error::InvalidConfiguration));
        }

        auto effective_options = options;
        effective_options.coherency = *runtime_coherency_result;
        SharedMemory mem {
            .size = size,
            .aligned_size = *aligned_size,
            .binding = {
                .requested = options,
                .effective = effective_options,
                .backing = binding::BackingKind::CudaRegisteredHost,
                .verification = binding::BindingVerification::BackendContract,
                .same_backing = true,
            },
            .context = nullptr
        };

        // 1. Allocate on CPU
        auto res = cpu_allocate(mem);
        if (!res) {
             ULOG(ERROR) << "CPU memory allocation failed: " << res.error().message();
             return std::unexpected(res.error());
        }

        // 2. Register to GPU (Bind)
        // If it's a regular WB memory or UC memory, we register it to allow GPU access (Pinned).
        // CUDA Unified Memory (Managed) is another option (cudaMallocManaged) but here we follow the bind pattern:
        // Alloc Host -> Register.
        
        res = gpu_register(mem);
        if (!res) {
             ULOG(ERROR) << "GPU memory registration failed: " << res.error().message();
             auto cleanup = cpu_deallocate(mem);
             if (!cleanup) {
                 ULOG(ERROR) << "CPU memory deallocation failed after GPU "
                                "registration failure: "
                             << cleanup.error().message();
             }
             return std::unexpected(res.error());
        }

        UDLOG(INFO) << "CudaCore::impl_bind success host_ptr=" << mem.host_ptr << ", device_ptr=" << mem.device_ptr;
        return mem;
    }

    Result<void> impl_unbind(SharedMemory& mem) {
        if (mem.context != nullptr) {
            if (mem.context != this) {
                return std::unexpected(
                    std::make_error_code(std::errc::invalid_argument));
            }
            {
                std::scoped_lock lock(m_external_bindings_mutex);
                auto binding_it = m_external_bindings.find(mem.host_ptr);
                if (binding_it == m_external_bindings.end()) {
                    return std::unexpected(
                        std::make_error_code(std::errc::invalid_argument));
                }
                auto result = binding_it->second->free(mem.host_ptr);
                if (!result) return result;
                m_external_bindings.erase(binding_it);
            }
            mem.host_ptr = nullptr;
            mem.device_ptr = nullptr;
            mem.size = 0;
            mem.aligned_size = 0;
            mem.context = nullptr;
            return {};
        }

        auto res = gpu_unregister(mem);
        if (!res) {
             ULOG(ERROR) << "GPU memory unregistration failed: " << res.error().message();
             return std::unexpected(res.error());
        }
        res = cpu_deallocate(mem);
        if (!res) {
             ULOG(ERROR) << "CPU memory deallocation failed: " << res.error().message();
             return std::unexpected(res.error());
        }
        return {};
    }

    UCMemoryManager* get_uc_manager() {
        return m_uc_manager.get();
    }

    // Public wrappers for internal methods to support benchmarks
    Result<void> cpu_allocate_external(SharedMemory& mem) {
        return cpu_allocate(mem);
    }
    Result<void> cpu_deallocate_external(SharedMemory& mem) {
        return cpu_deallocate(mem);
    }
    Result<void> gpu_register_external(SharedMemory& mem) {
        return gpu_register(mem);
    }
    Result<void> gpu_unregister_external(SharedMemory& mem) {
        return gpu_unregister(mem);
    }
    size_t get_aligned_size_external(size_t size, binding::PageSize page_size) {
        const auto aligned_size = get_aligned_size(size, page_size);
        if (!aligned_size) {
            throw std::overflow_error(
                "requested size cannot be aligned without overflow");
        }
        return *aligned_size;
    }
    Result<SharedMemory> bind_external(
        size_t size, const binding::BindOptions& options) {
        return impl_bind(size, options);
    }
    Result<void> unbind_external(SharedMemory& mem) {
        return impl_unbind(mem);
    }

    __attribute__((always_inline))
    void impl_flush_for_write(void* addr, size_t size, access::FlushScope scope) {
        if (scope == access::FlushScope::None) return;
        if (scope == access::FlushScope::FlushCoarse ||
            scope == access::FlushScope::InvalCoarse) {
            ULOG(ERROR) << "Coarse CUDA host cache maintenance is unavailable";
            return;
        }
#if defined(__aarch64__)
        uint64_t ctr_el0;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr_el0));
        const size_t line_size = 4UL << ((ctr_el0 >> 16) & 0xf);
        uintptr_t start = (uintptr_t)addr & ~(line_size - 1);
        uintptr_t end = (uintptr_t)addr + size;

        for (uintptr_t p = start; p < end; p += line_size) {
             asm volatile("dc cvac, %0" : : "r" (p) : "memory");
        }
        asm volatile("dsb sy" : : : "memory");
#elif defined(__x86_64__)
        // x86 Implementation (Generic Cuda host)
        // Use clflush
         const size_t line_size = 64;
         uint8_t* ptr = static_cast<uint8_t*>(addr);
         uint8_t* end = ptr + size;
         while (ptr < end) {
             _mm_clflush(ptr);
             ptr += line_size;
         }
         _mm_sfence();
#else
        // Fallback or No-op
        (void)addr; (void)size; (void)scope;
#endif
    }

    __attribute__((always_inline))
    void impl_invalidate_for_read(void* addr, size_t size, access::FlushScope scope) {
        if (scope == access::FlushScope::None) return;
        if (scope == access::FlushScope::FlushCoarse ||
            scope == access::FlushScope::InvalCoarse) {
            ULOG(ERROR) << "Coarse CUDA host cache maintenance is unavailable";
            return;
        }
#if defined(__aarch64__)
        // DC IVAC is not accessible at EL0.  The caller must make the range
        // clean before a device writer starts, so CIVAC cannot write stale
        // dirty CPU data over a concurrent device update.
        uint64_t ctr_el0;
        asm volatile("mrs %0, ctr_el0" : "=r"(ctr_el0));
        const size_t line_size = 4UL << ((ctr_el0 >> 16) & 0xf);
        uintptr_t start = (uintptr_t)addr & ~(line_size - 1);
        uintptr_t end = (uintptr_t)addr + size;

        for (uintptr_t p = start; p < end; p += line_size) {
             asm volatile("dc civac, %0" : : "r" (p) : "memory");
        }
        asm volatile("dsb sy" : : : "memory");
#elif defined(__x86_64__)
        // x86 Implementation
        // Same as flush for x86 usually (clflush invalidates)
        impl_flush_for_write(addr, size, scope);
#else
        (void)addr; (void)size; (void)scope;
#endif
    }
};

} // namespace umsh::backends::cuda

#endif // __UMSH_BACKEND_CUDA
