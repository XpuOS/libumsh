#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <memory>
#include <string>
#include <system_error>
#include <unordered_map>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <umsh/log/log.hpp>
#include <umsh/types.hpp>
#include <umsh/uapi/arm64_attr_mmap_ioctl.h>
#include <umsh/utils/error.hpp>

#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

namespace umsh::utils::arm64_attr_mmap {

static_assert(ATTRMAP_ABI_VERSION == 2U, "unsupported arm64_attr_mmap ABI");
static_assert(sizeof(attrmap_config) == 56, "arm64_attr_mmap ABI size changed");
static_assert(offsetof(attrmap_config, mapping_size) == 24,
              "arm64_attr_mmap ABI layout changed");
static_assert(offsetof(attrmap_config, reserved) == 32,
              "arm64_attr_mmap ABI layout changed");
static_assert(_IOC_TYPE(ATTRMAP_IOC_CONFIG) == ATTRMAP_IOC_MAGIC,
              "arm64_attr_mmap ioctl type changed");
static_assert(_IOC_NR(ATTRMAP_IOC_CONFIG) == 0x01,
              "arm64_attr_mmap ioctl number changed");
static_assert(_IOC_SIZE(ATTRMAP_IOC_CONFIG) == sizeof(attrmap_config),
              "arm64_attr_mmap ioctl payload changed");

inline constexpr unsigned int kAttrmapAbiVersion = ATTRMAP_ABI_VERSION;
inline constexpr const char* kAttrmapDeviceName = ATTRMAP_DEVICE_NAME;
inline constexpr const char* kAttrmapDevicePath = ATTRMAP_DEVICE_PATH;

enum class PageKind {
    Page4K = ATTRMAP_PAGE_4K,
    Page2M = ATTRMAP_PAGE_2M,
};

enum class Shareability {
    Inner = ATTRMAP_SH_INNER,
    Outer = ATTRMAP_SH_OUTER,
};

enum class Attr {
    WriteBack = ATTRMAP_ATTR_WB,
    Uncached = ATTRMAP_ATTR_UC,
};

inline std::string get_page_kind_name(PageKind page_kind) {
    switch (page_kind) {
        case PageKind::Page4K: return "4K";
        case PageKind::Page2M: return "2M";
        default: return "Unknown";
    }
}

inline std::string get_shareability_name(Shareability shareability) {
    switch (shareability) {
        case Shareability::Inner: return "Inner";
        case Shareability::Outer: return "Outer";
        default: return "Unknown";
    }
}

inline std::string get_attr_name(Attr attr) {
    switch (attr) {
        case Attr::WriteBack: return "WB";
        case Attr::Uncached: return "UC";
        default: return "Unknown";
    }
}

class AttrMmapManager {
public:
    using ptr = std::unique_ptr<AttrMmapManager>;

    struct MemoryRegion {
        void* addr = nullptr;
        size_t size = 0;
        int fd = -1;
        PageKind page_kind = PageKind::Page2M;
        Shareability shareability = Shareability::Inner;
        Attr attr = Attr::WriteBack;
    };

    [[nodiscard]]
    static Result<ptr> create(std::string device_path = kAttrmapDevicePath) {
#if !defined(__aarch64__)
        (void)device_path;
        return std::unexpected(std::make_error_code(std::errc::operation_not_supported));
#else
        if (::access(device_path.c_str(), R_OK | W_OK) != 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "Failed to access arm64_attr_mmap device " << device_path << ": " << ec.message();
            return std::unexpected(ec);
        }

        return ptr(new AttrMmapManager(std::move(device_path)));
#endif
    }

    ~AttrMmapManager() {
        free_all();
    }

    AttrMmapManager(const AttrMmapManager&) = delete;
    AttrMmapManager& operator=(const AttrMmapManager&) = delete;

    AttrMmapManager(AttrMmapManager&& other) noexcept
        : device_path_(std::move(other.device_path_)),
          memory_regions_(std::move(other.memory_regions_)) {
        other.memory_regions_.clear();
    }

    AttrMmapManager& operator=(AttrMmapManager&& other) noexcept {
        if (this != &other) {
            free_all();
            device_path_ = std::move(other.device_path_);
            memory_regions_ = std::move(other.memory_regions_);
            other.memory_regions_.clear();
        }
        return *this;
    }

    [[nodiscard]]
    Result<void*> alloc(size_t size_bytes,
                        PageKind page_kind = PageKind::Page2M,
                        Shareability shareability = Shareability::Inner,
                        Attr attr = Attr::WriteBack) {
#if !defined(__aarch64__)
        (void)size_bytes;
        (void)page_kind;
        (void)shareability;
        (void)attr;
        return std::unexpected(std::make_error_code(std::errc::operation_not_supported));
#else
        if (size_bytes == 0) {
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }

        const size_t aligned_size = align_size(size_bytes, page_kind);
        int fd = ::open(device_path_.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "open(" << device_path_ << ") failed: " << ec.message();
            return std::unexpected(ec);
        }

        attrmap_config cfg{};
        cfg.abi_version = kAttrmapAbiVersion;
        cfg.page_kind = map_page_kind(page_kind);
        cfg.shareability = map_shareability(shareability);
        cfg.attr_index = map_attr(attr);
        cfg.mapping_mode = select_mapping_mode(page_kind);
        cfg.mapping_size = aligned_size;

        if (::ioctl(fd, ATTRMAP_IOC_CONFIG, &cfg) != 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "ATTRMAP_IOC_CONFIG failed: " << ec.message();
            ::close(fd);
            return std::unexpected(ec);
        }

        if (cfg.mapping_size == 0) {
            ::close(fd);
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }

        void* mapped_addr = nullptr;
        if (page_kind == PageKind::Page2M) {
            mapped_addr = map_aligned_region(fd, static_cast<size_t>(cfg.mapping_size), huge_page_bytes());
        } else {
            mapped_addr = ::mmap(nullptr,
                                 static_cast<size_t>(cfg.mapping_size),
                                 PROT_READ | PROT_WRITE,
                                 MAP_SHARED,
                                 fd,
                                 0);
        }

        if (mapped_addr == MAP_FAILED) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "mmap() for arm64_attr_mmap failed: " << ec.message();
            ::close(fd);
            return std::unexpected(ec);
        }

        memory_regions_.emplace(mapped_addr, MemoryRegion{
            .addr = mapped_addr,
            .size = static_cast<size_t>(cfg.mapping_size),
            .fd = fd,
            .page_kind = page_kind,
            .shareability = shareability,
            .attr = attr,
        });

        return mapped_addr;
#endif
    }

    [[nodiscard]]
    Result<void> free(void* ptr) {
        auto it = memory_regions_.find(ptr);
        if (it == memory_regions_.end()) {
            return std::unexpected(std::make_error_code(std::errc::invalid_argument));
        }

        MemoryRegion& region = it->second;
        if (::munmap(region.addr, region.size) != 0) {
            std::error_code ec(errno, std::generic_category());
            ULOG(ERROR) << "munmap failed for arm64_attr_mmap region: " << ec.message();
            // Keep the mapping and its fd tracked so an explicit retry or the
            // manager destructor can attempt cleanup again.
            return std::unexpected(ec);
        }

        std::error_code close_error;
        if (region.fd >= 0) {
            if (::close(region.fd) != 0) {
                close_error = std::error_code(errno, std::generic_category());
                ULOG(ERROR) << "close failed for arm64_attr_mmap region: "
                            << close_error.message();
            }
            region.fd = -1;
        }

        memory_regions_.erase(it);
        if (close_error) {
            return std::unexpected(close_error);
        }
        return {};
    }

    void free_all() {
        for (const auto& [addr, region] : memory_regions_) {
            (void)addr;
            if (region.addr && region.size > 0 &&
                ::munmap(region.addr, region.size) != 0) {
                std::error_code ec(errno, std::generic_category());
                ULOG(ERROR) << "destructor munmap failed for arm64_attr_mmap region: "
                            << ec.message();
            }
            if (region.fd >= 0 && ::close(region.fd) != 0) {
                std::error_code ec(errno, std::generic_category());
                ULOG(ERROR) << "destructor close failed for arm64_attr_mmap region: "
                            << ec.message();
            }
        }
        memory_regions_.clear();
    }

    size_t get_size(void* ptr) const {
        auto it = memory_regions_.find(ptr);
        return it == memory_regions_.end() ? 0 : it->second.size;
    }

    static size_t align_size(size_t size_bytes, PageKind page_kind) {
        const size_t alignment = page_kind == PageKind::Page2M ? huge_page_bytes() : page_bytes();
        return (size_bytes + alignment - 1) & ~(alignment - 1);
    }

    static constexpr size_t page_bytes() {
        return 4 * 1024;
    }

    static constexpr size_t huge_page_bytes() {
        return 2 * 1024 * 1024;
    }

private:
    std::string device_path_;
    std::unordered_map<void*, MemoryRegion> memory_regions_;

    explicit AttrMmapManager(std::string device_path) : device_path_(std::move(device_path)) {}

    static std::uint32_t map_page_kind(PageKind page_kind) {
        return page_kind == PageKind::Page2M ? ATTRMAP_PAGE_2M : ATTRMAP_PAGE_4K;
    }

    static std::uint32_t map_shareability(Shareability shareability) {
        return shareability == Shareability::Outer ? ATTRMAP_SH_OUTER : ATTRMAP_SH_INNER;
    }

    static std::uint32_t map_attr(Attr attr) {
        return attr == Attr::Uncached ? ATTRMAP_ATTR_UC : ATTRMAP_ATTR_WB;
    }

    static std::uint32_t select_mapping_mode(PageKind page_kind) {
        return page_kind == PageKind::Page2M ? ATTRMAP_MODE_PFNMAP
                                             : ATTRMAP_MODE_MIXEDMAP;
    }

    static void* map_aligned_region(int fd, size_t len, size_t alignment) {
        const size_t reserve_len = len + alignment;
        void* reserve = ::mmap(nullptr, reserve_len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (reserve == MAP_FAILED) {
            return MAP_FAILED;
        }

        const auto base_addr = reinterpret_cast<std::uintptr_t>(reserve);
        const auto aligned_addr = (base_addr + alignment - 1) & ~(static_cast<std::uintptr_t>(alignment) - 1);
        const size_t prefix_len = static_cast<size_t>(aligned_addr - base_addr);
        const auto suffix_addr = aligned_addr + len;
        const size_t suffix_len = static_cast<size_t>((base_addr + reserve_len) - suffix_addr);

        if (prefix_len > 0 && ::munmap(reinterpret_cast<void*>(base_addr), prefix_len) != 0) {
            const auto saved_errno = errno;
            ::munmap(reserve, reserve_len);
            errno = saved_errno;
            return MAP_FAILED;
        }

        if (suffix_len > 0 && ::munmap(reinterpret_cast<void*>(suffix_addr), suffix_len) != 0) {
            const auto saved_errno = errno;
            ::munmap(reinterpret_cast<void*>(aligned_addr), len);
            errno = saved_errno;
            return MAP_FAILED;
        }

        if (::munmap(reinterpret_cast<void*>(aligned_addr), len) != 0) {
            return MAP_FAILED;
        }

        return ::mmap(reinterpret_cast<void*>(aligned_addr),
                      len,
                      PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_FIXED_NOREPLACE,
                      fd,
                      0);
    }
};

inline binding::CpuCachePolicy to_cpu_cache_policy(Attr attr) {
    return attr == Attr::Uncached ? binding::CpuCachePolicy::Uncached
                                  : binding::CpuCachePolicy::WriteBack;
}

inline binding::PageSize to_binding_page_size(PageKind page_kind) {
    return page_kind == PageKind::Page2M ? binding::PageSize::HugePage
                                         : binding::PageSize::Default;
}

}  // namespace umsh::utils::arm64_attr_mmap
