#pragma once
#include "umsh/types.hpp"
#ifdef __UMSH_BACKEND_INTEL

#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <cstddef>
#include <memory>
#include <cstring>
#include <expected>
#include <optional>
#include <stdexcept>
#include <sys/types.h>
#include <immintrin.h> 
#include <sys/mman.h>

#include <umsh/core/base.hpp>
#include <umsh/core/backends/intel/ocl/ext.hpp>
#include <umsh/core/backends/intel/ocl/context.hpp>
#include <umsh/core/backends/intel/ocl/error.hpp>

#include <umsh/log/log.hpp>
#include <umsh/utils/alignment.hpp>
#include <umsh/utils/intel.hpp>
#include <umsh/utils/error.hpp>
#include <umsh/utils/uc_mem.hpp>
#include <umsh/utils/wbinvd.hpp>

namespace umsh::backends::intel {

using namespace umsh::utils::uc_mem;

struct IntelBindContext {

};

/**
 * @class IntelCore
 * @brief Intel-specific implementation of the Core CRTP interface
 * 
 * Manages Intel CPU-GPU unified memory binding using:
 * - UCMemoryManager for uncacheable memory regions
 * - IntelMemoryFactory for cache and page table configurations
 */
class IntelCore : public core::Core<IntelCore> {
private:
    using ptr = std::unique_ptr<IntelCore>;
    IntelCore() = default;

    UCMemoryManager::ptr m_uc_manager;
    utils::wbinvd::WbinvdHelper::ptr m_wbinvd_helper;
    ocl::Context::ptr m_ocl_context;

    bool m_feature_uc = false;
    bool m_feature_wbinvd = false;
    bool m_is_initialized = false;
    std::error_code m_wbinvd_error;

    std::optional<size_t> get_aligned_size(size_t size,
                                           binding::PageSize page_size) {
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

        auto ptr = *res;
        if (!ptr) {
            ULOG(ERROR) << "UCMemoryManager returned null pointer";
            return std::unexpected(std::make_error_code(std::errc::operation_not_supported));
        }

        return *res;
    }

    Result<void> cpu_allocate(SharedMemory& mem) {
        if (mem.binding.effective.cpu_cache ==
            binding::CpuCachePolicy::WriteCombined) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_supported));
        }
        // UC Memory
        if (mem.binding.effective.cpu_cache ==
            binding::CpuCachePolicy::Uncached) {
            mem.aligned_size = (mem.size + 2 * MB - 1) & ~(2 * MB - 1);
            auto res = cpu_allocate_uc(mem.aligned_size);
            if (!res) {
                return std::unexpected(res.error());
            }
            mem.host_ptr = *res;
            return {};
        }

        // WB Memory
        switch (mem.binding.effective.page_size) {
            case binding::PageSize::Default: {
                // 4K pages
                auto ptr = mmap(
                    nullptr, mem.aligned_size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE,
                    -1, 0
                );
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
                auto ptr = mmap(
                    nullptr, mem.aligned_size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE | MAP_HUGETLB,
                    -1, 0
                );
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
                auto ptr = mmap(
                    nullptr, mem.aligned_size,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1, 0
                );
                if (ptr == MAP_FAILED) {
                    std::error_code ec(errno, std::generic_category());
                    ULOG(ERROR) << "mmap failed for WB THP pages: " << strerror(ec.value());
                    return std::unexpected(ec);
                }
                if (mem.aligned_size >= 2 * MB) {
                    if (madvise(ptr, mem.aligned_size, MADV_HUGEPAGE) != 0) {
                        std::error_code ec(errno, std::generic_category());
                        ULOG(ERROR) << "madvise for THP failed: " << strerror(ec.value());
                        munmap(ptr, mem.aligned_size);
                        return std::unexpected(ec);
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
                mem.host_ptr = nullptr;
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
            mem.host_ptr = nullptr;
        }
        return {};
    }

    Result<void*> ocl_share(void* host_ptr, size_t size) {
        cl_mem_flags flags = CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR;
        cl_mem_alloc_flags_intel alloc_flags = CL_MEM_ALLOC_WRITE_COMBINED_INTEL;

        if (size >= 4L * 1024 * 1024 * 1024) {
            ULOG(WARNING) << "Allocating memory larger than 4GB. This may affect system performance.";
            flags |= CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL;
        }

        cl_mem_properties_intel properties[] = {
            CL_MEM_FLAGS, static_cast<cl_mem_properties_intel>(flags),
            CL_MEM_ALLOC_FLAGS_INTEL, static_cast<cl_mem_properties_intel>(alloc_flags),
            CL_MEM_ALLOC_USE_HOST_PTR_INTEL, reinterpret_cast<cl_mem_properties_intel>(host_ptr),
            0
        };

        cl_int err;
        auto device_ptr = m_ocl_context->clSharedMemAllocINTEL(properties, size, 0, &err);
        if (err != CL_SUCCESS) {
            ULOG(ERROR) << "clSharedMemAllocINTEL failed: " << ocl::cl_get_error_string(err);
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        return device_ptr;
    }

    Result<void*> ocl_alloc(size_t size) {
        cl_mem_flags flags = CL_MEM_READ_WRITE;

        if (size >= 4L * 1024 * 1024 * 1024) {
            ULOG(WARNING) << "Allocating memory larger than 4GB. This may affect system performance.";
            flags |= CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL;
        }

        cl_mem_properties_intel properties[] = {
            CL_MEM_FLAGS, static_cast<cl_mem_properties_intel>(flags),
            0
        };

        cl_int err;
        auto device_ptr = m_ocl_context->clDeviceMemAllocINTEL(properties, size, 0, &err);
        if (err != CL_SUCCESS) {
            ULOG(ERROR) << "clDeviceMemAllocINTEL failed: " << ocl::cl_get_error_string(err);
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }

        return device_ptr;
    }

    Result<void> gpu_register(SharedMemory& mem) {
        if (mem.binding.effective.coherency != binding::Coherency::OneWayCC) {
            return std::unexpected(make_error_code(Error::UnsupportedBinding));
        }

        auto res = ocl_share(mem.host_ptr, mem.aligned_size);
        if (!res) {
            ULOG(ERROR) << "ocl_share failed for one-way coherent memory: "
                        << res.error().message();
            mem.device_ptr = nullptr;
            return std::unexpected(res.error());
        }
        mem.device_ptr = *res;
        return {};
    }

    Result<void> gpu_unregister(SharedMemory& mem) {
        UDLOG(INFO) << "oclMemFreeINTEL called for device_ptr=" << mem.device_ptr;
        if (!mem.device_ptr) {
            ULOG(ERROR) << "Attempted to unregister null device pointer";
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }
        const cl_int err = m_ocl_context->clMemFreeINTEL(mem.device_ptr);
        if (err != CL_SUCCESS) {
            ULOG(ERROR) << "clMemFreeINTEL failed: "
                        << ocl::cl_get_error_string(err);
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_permitted)
            );
        }
        mem.device_ptr = nullptr;
        return {};
    }

public:
    template <policy::Direction Direction, policy::ReadPolicy Policy>
    static constexpr bool static_read_policy_possible =
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
        Direction == policy::Direction::CpuToGpu ||
        Policy != policy::ReadPolicy::Bypass;
#else
        Direction == policy::Direction::CpuToGpu
            ? Policy == policy::ReadPolicy::Alone
            : Policy != policy::ReadPolicy::Bypass;
#endif

    template <policy::Direction Direction, policy::WritePolicy Policy>
    static constexpr bool static_write_policy_possible =
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
        Direction == policy::Direction::GpuToCpu ||
        Policy != policy::WritePolicy::Bypass;
#else
        Direction == policy::Direction::GpuToCpu
            ? Policy == policy::WritePolicy::Alone
            : Policy != policy::WritePolicy::Bypass;
#endif

    /**
     * @brief Factory method to create IntelCore
     * 
     * Initializes the UCMemoryManager and other required resources.
     * May fail if the /dev/uc_mem device is not available.
     * 
     * @return Result containing IntelCore instance or error
     */
    [[nodiscard]] static Result<ptr> create() {
        auto core = ptr(new IntelCore());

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

        // Create WbinvdHelper
        auto wbinvd_helper_result = utils::wbinvd::WbinvdHelper::create();
        if (!wbinvd_helper_result) {
            ULOG(WARNING) << "Failed to create WbinvdHelper: " << wbinvd_helper_result.error().message() << ", WBINVD cache management will be unavailable.";
            core->m_wbinvd_helper = nullptr;
            core->m_feature_wbinvd = false;
        } else {
            UDLOG(INFO) << "WbinvdHelper created successfully";
            core->m_wbinvd_helper = std::move(*wbinvd_helper_result);
            core->m_feature_wbinvd = true;
        }
        
        UDLOG(INFO) << "IntelCore initialized successfully";
        return core;
    }

    [[nodiscard]] Result<void> impl_initialize(int device) {
        if (m_is_initialized) {
            return std::unexpected(std::make_error_code(std::errc::resource_unavailable_try_again));
        }

        UDLOG(INFO) << "IntelCore::impl_initialize called for device=" << device;
        m_ocl_context = std::make_unique<ocl::Context>(device);

        m_is_initialized = true;
        return {};
    }

    [[nodiscard]] Result<binding::Coherency>
    impl_runtime_default_coherency() const {
        if (!m_is_initialized) {
            return std::unexpected(
                std::make_error_code(std::errc::operation_not_permitted));
        }
        return binding::Coherency::OneWayCC;
    }

    [[nodiscard]] policy::PolicyCapability impl_query_read_policy(
        const policy::CapabilityQuery& query,
        const policy::ReadOptions& options) const {
        using namespace policy;
        const auto finish = [&query](PolicyCapability capability) {
            return mark_unvalidated_boundary(std::move(capability),
                                             query.boundary);
        };
        if (!query.same_backing ||
            (query.backing != binding::BackingKind::Unknown &&
             query.backing != binding::BackingKind::IntelUserptrUsm)) {
            return unsupported(
                UnsupportedCause::Binding,
                "canonical Intel data transfer requires same-backing userptr USM");
        }
        if (query.binding.cpu_cache ==
                binding::CpuCachePolicy::WriteCombined ||
            query.binding.gpu_cache !=
                binding::GpuCachePolicy::RuntimeDefault ||
            query.binding.coherency != binding::Coherency::OneWayCC &&
            query.binding.coherency != binding::Coherency::RuntimeDefault) {
            return unsupported(
                UnsupportedCause::Binding,
                "Intel same-backing userptr supports WriteBack/Uncached, "
                "RuntimeDefault GPU cache, and OneWayCC only");
        }
        if (query.binding.cpu_cache == binding::CpuCachePolicy::Uncached &&
            !m_feature_uc) {
            return unsupported(UnsupportedCause::Binding,
                               "the UC mapping helper is unavailable");
        }
        const bool gpu_reader = query.direction == Direction::CpuToGpu;

        if (options.policy == ReadPolicy::Alone) {
            return finish(select_implementation(
                supported(gpu_reader ? "intel.gpu.read.alone"
                                     : "intel.cpu.read.alone"),
                options.implementation, Mechanism::Native,
                Granularity::Fine));
        }

        if (options.policy == ReadPolicy::Bypass) {
            if (gpu_reader) {
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
                return finish(select_implementation(
                    supported("intel.gpu.lsc.load.l1uc_l3uc",
                              "validated full GPU cache-hierarchy bypass"),
                    options.implementation, Mechanism::Instruction,
                    Granularity::Fine));
#else
                return unsupported(
                    UnsupportedCause::Implementation,
                    "this Intel GPU has no registered LSC bypass load");
#endif
            }
            return unsupported(
                UnsupportedCause::Implementation,
                "CPU Read-Bypass requires a registered DMA implementation; "
                "an Uncached binding with an ordinary load is Read-Alone");
        }

        if (gpu_reader) {
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
            return finish(select_implementation(
                options.implementation,
                {{experimental(
                      "intel.gpu.lsc.invalidate.thread",
                      "must pass per-device persistent-kernel correctness"),
                  Mechanism::Instruction, Granularity::Coarse,
                  CooperationScope::Thread},
                 {experimental(
                      "intel.gpu.lsc.invalidate.block",
                      "must pass per-device persistent-kernel correctness"),
                  Mechanism::Instruction, Granularity::Coarse,
                  CooperationScope::Block}}));
#else
            return unsupported(
                UnsupportedCause::Implementation,
                "this Intel GPU has no registered intra-kernel LSC invalidate");
#endif
        }

        return finish(select_implementation(
            options.implementation,
            {{supported("intel.cpu.clflushopt.invalidate.fine"),
              Mechanism::Instruction, Granularity::Fine,
              CooperationScope::Thread},
             {m_feature_wbinvd
                  ? supported("intel.cpu.wbinvd.invalidate.coarse")
                  : unsupported(UnsupportedCause::Implementation,
                                "WBINVD helper is unavailable"),
              Mechanism::DriverCommand, Granularity::Coarse,
              CooperationScope::Thread}}));
    }

    [[nodiscard]] policy::PolicyCapability impl_query_write_policy(
        const policy::CapabilityQuery& query,
        const policy::WriteOptions& options) const {
        using namespace policy;
        const auto finish = [&query](PolicyCapability capability) {
            return mark_unvalidated_boundary(std::move(capability),
                                             query.boundary);
        };
        if (!query.same_backing ||
            (query.backing != binding::BackingKind::Unknown &&
             query.backing != binding::BackingKind::IntelUserptrUsm)) {
            return unsupported(
                UnsupportedCause::Binding,
                "canonical Intel data transfer requires same-backing userptr USM");
        }
        if (query.binding.cpu_cache ==
                binding::CpuCachePolicy::WriteCombined ||
            query.binding.gpu_cache !=
                binding::GpuCachePolicy::RuntimeDefault ||
            query.binding.coherency != binding::Coherency::OneWayCC &&
            query.binding.coherency != binding::Coherency::RuntimeDefault) {
            return unsupported(
                UnsupportedCause::Binding,
                "Intel same-backing userptr supports WriteBack/Uncached, "
                "RuntimeDefault GPU cache, and OneWayCC only");
        }
        if (query.binding.cpu_cache == binding::CpuCachePolicy::Uncached &&
            !m_feature_uc) {
            return unsupported(UnsupportedCause::Binding,
                               "the UC mapping helper is unavailable");
        }
        const bool gpu_writer = query.direction == Direction::GpuToCpu;

        if (options.policy == WritePolicy::Alone) {
            return finish(select_implementation(
                supported(gpu_writer ? "intel.gpu.write.alone"
                                     : "intel.cpu.write.alone"),
                options.implementation, Mechanism::Native,
                Granularity::Fine));
        }

        if (options.policy == WritePolicy::Bypass) {
            if (gpu_writer) {
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
                return finish(select_implementation(
                    supported("intel.gpu.lsc.store.l1uc_l3uc",
                              "validated full GPU cache-hierarchy bypass"),
                    options.implementation, Mechanism::Instruction,
                    Granularity::Fine));
#else
                return unsupported(
                    UnsupportedCause::Implementation,
                    "this Intel GPU has no registered LSC bypass store");
#endif
            }
            return unsupported(
                UnsupportedCause::Implementation,
                "CPU Write-Bypass requires a registered DMA implementation; "
                "an Uncached binding with an ordinary store is Write-Alone");
        }

        if (gpu_writer) {
#if defined(__UMSH_GPU_INTEL_ARL) || defined(__UMSH_GPU_INTEL_MTL) || \
    defined(__UMSH_GPU_INTEL_LNL)
            return finish(select_implementation(
                options.implementation,
                {{experimental(
                      "intel.gpu.lsc.evict_to_memory.thread",
                      "must pass per-device persistent-kernel correctness"),
                  Mechanism::Instruction, Granularity::Coarse,
                  CooperationScope::Thread},
                 {experimental(
                      "intel.gpu.lsc.evict_to_memory.block",
                      "must pass per-device persistent-kernel correctness"),
                  Mechanism::Instruction, Granularity::Coarse,
                  CooperationScope::Block}}));
#else
            return unsupported(
                UnsupportedCause::Implementation,
                "this Intel GPU has no registered intra-kernel LSC flush");
#endif
        }

        return finish(select_implementation(
            options.implementation,
            {{supported("intel.cpu.clflushopt.flush.fine"),
              Mechanism::Instruction, Granularity::Fine,
              CooperationScope::Thread},
             {m_feature_wbinvd
                  ? supported("intel.cpu.wbinvd.flush.coarse")
                  : unsupported(UnsupportedCause::Implementation,
                                "WBINVD helper is unavailable"),
              Mechanism::DriverCommand, Granularity::Coarse,
              CooperationScope::Thread}}));
    }
    
    /**
     * @brief Bind (allocate) memory on Intel platform
     */
    [[nodiscard]] Result<SharedMemory> impl_bind(
        size_t size, const binding::BindOptions& options
    ) {
        if (!m_is_initialized) {
            ULOG(ERROR) << "IntelCore::impl_bind called before initialization";
            return std::unexpected(std::make_error_code(std::errc::operation_not_permitted));
        }
        if (size == 0 ||
            options.cpu_cache == binding::CpuCachePolicy::WriteCombined ||
            (options.cpu_cache == binding::CpuCachePolicy::Uncached &&
             !m_feature_uc) ||
            options.gpu_cache != binding::GpuCachePolicy::RuntimeDefault ||
            (options.coherency != binding::Coherency::OneWayCC &&
             options.coherency != binding::Coherency::RuntimeDefault)) {
            ULOG(ERROR) << "Requested Intel binding is not implemented";
            return std::unexpected(make_error_code(Error::UnsupportedBinding));
        }

        UDLOG(INFO) << "IntelCore::impl_bind called with size=" << size;

        const auto aligned_size = get_aligned_size(size, options.page_size);
        if (!aligned_size) {
            ULOG(ERROR) << "Requested Intel binding size overflows alignment";
            return std::unexpected(make_error_code(Error::InvalidConfiguration));
        }

        auto effective_options = options;
        effective_options.coherency = binding::Coherency::OneWayCC;
        SharedMemory mem {
            .size = size,
            .aligned_size = *aligned_size,
            .binding = {
                .requested = options,
                .effective = effective_options,
                .backing = binding::BackingKind::IntelUserptrUsm,
                .verification = binding::BindingVerification::BackendContract,
                .same_backing = true,
            },
            .context = nullptr
        };

        auto res = cpu_allocate(mem);
        if (!res) {
            ULOG(ERROR) << "CPU memory allocation failed: " << res.error().message();
            return std::unexpected(res.error());
        }
        UDLOG(INFO) << "IntelCore::impl_bind allocated host_ptr=" << mem.host_ptr << " of size=" << mem.aligned_size;

        res = gpu_register(mem);
        if (!res) {
            ULOG(ERROR) << "GPU memory registration failed: " << res.error().message();
            auto dealloc_res = cpu_deallocate(mem);
            if (!dealloc_res) {
                ULOG(ERROR) << "CPU memory deallocation failed after GPU registration failure: " << dealloc_res.error().message();
            }
            return std::unexpected(res.error());
        }
        UDLOG(INFO) << "IntelCore::impl_bind registered device_ptr=" << mem.device_ptr;

        return mem;
    }
    
    /**
     * @brief Unbind (deallocate) previously allocated memory on Intel platform
     */
    Result<void> impl_unbind(SharedMemory& mem) {
        // ULOG(INFO) << "IntelCore::impl_unbind called for ptr=" << mem.host_ptr;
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
    
    /**
     * @brief Get reference to UCMemoryManager
     */
    UCMemoryManager* get_uc_manager() {
        return m_uc_manager.get();
    }

    /**
     * @brief Get OpenCL context
     */
    ocl::Context* get_ocl_context() {
        return m_ocl_context.get();
    }

    std::error_code take_wbinvd_error() {
        const std::error_code error = m_wbinvd_error;
        m_wbinvd_error.clear();
        return error;
    }

    /**
     * @brief Flush cache for write operations (write-back to memory)
     * 
     */
    __attribute__((target("clflushopt")))
    void impl_flush_for_write(void* addr, size_t size, access::FlushScope scope) {
        switch (scope) {
            case access::FlushScope::FlushFine:
            case access::FlushScope::InvalFine: {
                auto buf = static_cast<uint8_t*>(addr);
                uint8_t* buf_end = buf + size;
                while (buf < buf_end) {
                    _mm_clflushopt(buf);
                    buf += CACHE_LINE_SIZE;
                }
                _mm_sfence();
                break;
            }
            case access::FlushScope::FlushCoarse:
            case access::FlushScope::InvalCoarse: {
                if (m_feature_wbinvd && m_wbinvd_helper) {
                    auto result = m_wbinvd_helper->flush();
                    if (!result) {
                        m_wbinvd_error = result.error();
                        ULOG(ERROR) << "WBINVD execution failed: "
                                    << result.error().message();
                    }
                } else {
                    m_wbinvd_error = std::make_error_code(
                        std::errc::operation_not_supported);
                    ULOG(ERROR) << "WBINVD requested but WbinvdHelper is unavailable";
                }
                break;
            }
            case access::FlushScope::None:
                break;
            default:
                ULOG(ERROR) << "Unsupported flush scope.";
                break;
        }
    }

    /**
     * @brief Invalidate cache for read operations (ensure reading latest data)
     * 
     * Uses the same Intel instructions as flush_for_write since cache line
     * invalidation and flushing use the same CPU instructions on x86.
     */
    void impl_invalidate_for_read(void* addr, size_t size, access::FlushScope scope) {
        // On Intel x86, invalidation uses the same instructions as flush
        impl_flush_for_write(addr, size, scope);
    }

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
};

}  // namespace umsh::backends::intel

#endif  // __UMSH_BACKEND_INTEL
