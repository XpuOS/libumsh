#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <umsh/common.hpp>

namespace umsh {

namespace binding {

// Page size options for memory creation (Physical memory)
enum class PageSize {
    // 4KB pages (Default)
    Default = 0,
    // 2MB pages (Hugetlb)
    HugePage,
    // Transparent Huge Pages (Madvise)
    THP,
};

inline std::string get_page_size_name(PageSize page_size) {
    switch (page_size) {
        case PageSize::Default: return "Default";
        case PageSize::HugePage: return "HugePage";
        case PageSize::THP: return "THP";
        default: return "Unknown";
    }
}

// Cache policy options for page table configuration (CPU side)
enum class CpuCachePolicy {
    // Write-Back Cache (Default)
    WriteBack = 0,
    // Uncached (Need special kernel module support)
    Uncached = 1,
    // CUDA host write-combined request (distinct from a true UC mapping)
    WriteCombined = 2,
};

inline std::string get_cpu_cache_policy_name(CpuCachePolicy cache_policy) {
    switch (cache_policy) {
        case CpuCachePolicy::WriteBack: return "WriteBack";
        case CpuCachePolicy::Uncached: return "Uncached";
        case CpuCachePolicy::WriteCombined: return "WriteCombined";
        default: return "Unknown";
    }
}

// Data coherency options for page table configuration (GPU side)
enum class Coherency {
    RuntimeDefault = 0,
    NoCC,
    OneWayCC,
    TwoWayCC,
};

inline std::string get_coherency_name(Coherency coherency) {
    switch (coherency) {
        case Coherency::RuntimeDefault: return "RuntimeDefault";
        case Coherency::NoCC: return "NoCC";
        case Coherency::OneWayCC: return "OneWayCC";
        case Coherency::TwoWayCC: return "TwoWayCC";
        default: return "Unknown";
    }
}

// GPU-side page-table cache policy. This is independent from CpuCachePolicy
// and from the directionality selected by Coherency.
enum class GpuCachePolicy {
    RuntimeDefault = 0,
    Cached,
    Uncached,
};

inline std::string get_gpu_cache_policy_name(GpuCachePolicy gpu_cache_policy) {
    switch (gpu_cache_policy) {
        case GpuCachePolicy::RuntimeDefault: return "RuntimeDefault";
        case GpuCachePolicy::Cached: return "Cached";
        case GpuCachePolicy::Uncached: return "Uncached";
        default: return "Unknown";
    }
}

struct BindOptions {
    PageSize page_size = PageSize::Default;
    CpuCachePolicy cpu_cache = CpuCachePolicy::WriteBack;
    GpuCachePolicy gpu_cache = GpuCachePolicy::RuntimeDefault;
    Coherency coherency = Coherency::RuntimeDefault;

    friend bool operator==(const BindOptions&, const BindOptions&) = default;
};

enum class BackingKind {
    Unknown = 0,
    HostOnly,
    IntelUserptrUsm,
    IntelDeviceUsm,
    CudaRegisteredHost,
    CudaExternalHost,
    CudaDevice,
    ArmAttrMmap,
};

inline std::string get_backing_kind_name(BackingKind backing) {
    switch (backing) {
        case BackingKind::HostOnly: return "HostOnly";
        case BackingKind::IntelUserptrUsm: return "IntelUserptrUsm";
        case BackingKind::IntelDeviceUsm: return "IntelDeviceUsm";
        case BackingKind::CudaRegisteredHost: return "CudaRegisteredHost";
        case BackingKind::CudaExternalHost: return "CudaExternalHost";
        case BackingKind::CudaDevice: return "CudaDevice";
        case BackingKind::ArmAttrMmap: return "ArmAttrMmap";
        case BackingKind::Unknown:
        default: return "Unknown";
    }
}

enum class BindingVerification {
    RequestedOnly = 0,
    BackendContract,
    DriverVerified,
};

inline std::string get_binding_verification_name(
    BindingVerification verification) {
    switch (verification) {
        case BindingVerification::RequestedOnly: return "RequestedOnly";
        case BindingVerification::BackendContract: return "BackendContract";
        case BindingVerification::DriverVerified: return "DriverVerified";
        default: return "Unknown";
    }
}

struct BindingInfo {
    BindOptions requested{};
    BindOptions effective{};
    BackingKind backing = BackingKind::Unknown;
    BindingVerification verification = BindingVerification::RequestedOnly;
    bool same_backing = true;
};

}  // namespace binding

namespace access {

// Access method for memory operations
enum class AccessMethod {
    // Normal access (no special cache handling)
    Alone = 0,
    // Access with explicit cache flush operations
    Flush,
    // Bypass cache (direct memory access, not yet supported)
    Bypass,
};

inline std::string get_access_method_name(AccessMethod access_method) {
    switch (access_method) {
        case AccessMethod::Alone: return "Alone";
        case AccessMethod::Flush: return "Flush";
        case AccessMethod::Bypass: return "Bypass";
        default: return "Unknown";
    }
}

// Flush scope for cache synchronization
enum class FlushScope {
    // No flush operation
    None = 0,
    // Flush each cache line
    FlushFine,
    // Flush entire cache
    FlushCoarse,
    // Invalidate each cache line
    InvalFine,
    // Invalidate entire cache
    InvalCoarse,
};

inline std::string get_flush_scope_name(FlushScope flush_scope) {
    switch (flush_scope) {
        case FlushScope::None: return "None";
        case FlushScope::FlushFine: return "FlushFine";
        case FlushScope::FlushCoarse: return "FlushCoarse";
        case FlushScope::InvalFine: return "InvalFine";
        case FlushScope::InvalCoarse: return "InvalCoarse";
        default: return "Unknown";
    }
}

enum class GPUFlushScope {
    // No flush operation
    None = 0,
    // Flush at thread level
    Thread,
    // Flush at block level
    Block,
    // Flush at kernel level
    Kernel,
};

inline std::string get_gpu_flush_scope_name(GPUFlushScope gpu_flush_scope) {
    switch (gpu_flush_scope) {
        case GPUFlushScope::None: return "None";
        case GPUFlushScope::Thread: return "Thread";
        case GPUFlushScope::Block: return "Block";
        case GPUFlushScope::Kernel: return "Kernel";
        default: return "Unknown";
    }
}

}  // namespace access

struct SharedMemory {
    // Access pointers
    void* host_ptr = nullptr;
    void* device_ptr = nullptr;
    size_t size = 0;
    size_t aligned_size = 0;
    
    binding::BindingInfo binding{};

    // Bind Context
    void* context = nullptr;
};

}  // namespace umsh
