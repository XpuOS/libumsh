#pragma once

#include <cstddef>
#include <expected>
#include <filesystem>
#include <span>
#include <string>

#include <umsh/types.hpp>

namespace umsh::tools::benchmark {

struct PageSystemRequirement {
    binding::PageSize page_size = binding::PageSize::Default;
    size_t bytes_per_mapping = 0;
    size_t concurrent_mappings = 1;
};

class PageSystemRequirements {
public:
    std::expected<void, std::string> add_case(
        std::span<const PageSystemRequirement> requirements
    );

    [[nodiscard]] bool empty() const {
        return !requires_thp_madvise_ && required_hugetlb_pages_ == 0;
    }

    [[nodiscard]] bool requires_thp_madvise() const {
        return requires_thp_madvise_;
    }

    [[nodiscard]] size_t required_hugetlb_pages() const {
        return required_hugetlb_pages_;
    }

private:
    bool requires_thp_madvise_ = false;
    size_t required_hugetlb_pages_ = 0;
};

struct PageSystemPaths {
    std::filesystem::path meminfo = "/proc/meminfo";
    std::filesystem::path thp_enabled =
        "/sys/kernel/mm/transparent_hugepage/enabled";
    std::filesystem::path thp_2m_enabled =
        "/sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled";
    std::filesystem::path thp_defrag =
        "/sys/kernel/mm/transparent_hugepage/defrag";
    std::filesystem::path thp_pmd_size =
        "/sys/kernel/mm/transparent_hugepage/hpage_pmd_size";
};

std::expected<void, std::string> check_page_system_requirements(
    const PageSystemRequirements& requirements,
    const PageSystemPaths& paths = {}
);

}  // namespace umsh::tools::benchmark
