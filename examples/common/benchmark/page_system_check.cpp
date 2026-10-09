#include "page_system_check.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <system_error>

#include <umsh/common.hpp>
#include <umsh/log/log.hpp>

namespace umsh::tools::benchmark {
namespace {

constexpr size_t kHugePageBytes = 2 * MB;
constexpr uint64_t kHugePageSizeKiB = 2048;

std::expected<std::string, std::string> read_file(
    const std::filesystem::path& path
) {
    std::ifstream input(path);
    if (!input) {
        return std::unexpected(
            "cannot read " + path.string() + ": " +
            std::error_code(errno, std::generic_category()).message()
        );
    }

    std::ostringstream contents;
    contents << input.rdbuf();
    if (input.bad()) {
        return std::unexpected("failed while reading " + path.string());
    }
    return contents.str();
}

std::expected<std::string, std::string> parse_active_mode(
    const std::string& contents,
    const std::filesystem::path& path
) {
    const auto begin = contents.find('[');
    const auto end = contents.find(']', begin == std::string::npos ? 0 : begin + 1);
    if (begin == std::string::npos || end == std::string::npos || end == begin + 1) {
        return std::unexpected(
            "cannot parse the active mode in " + path.string() + ": " + contents
        );
    }
    return contents.substr(begin + 1, end - begin - 1);
}

std::expected<std::string, std::string> read_active_mode(
    const std::filesystem::path& path
) {
    auto contents = read_file(path);
    if (!contents) {
        return std::unexpected(contents.error());
    }
    return parse_active_mode(*contents, path);
}

std::expected<uint64_t, std::string> read_uint64(
    const std::filesystem::path& path
) {
    auto contents = read_file(path);
    if (!contents) {
        return std::unexpected(contents.error());
    }

    std::istringstream input(*contents);
    uint64_t value = 0;
    input >> value;
    if (!input || !(input >> std::ws).eof()) {
        return std::unexpected(
            "cannot parse an integer from " + path.string() + ": " + *contents
        );
    }
    return value;
}

struct HugeTlbInfo {
    std::optional<uint64_t> total;
    std::optional<uint64_t> free;
    uint64_t reserved = 0;
    std::optional<uint64_t> page_size_kib;
};

std::expected<HugeTlbInfo, std::string> read_hugetlb_info(
    const std::filesystem::path& path
) {
    std::ifstream input(path);
    if (!input) {
        return std::unexpected(
            "cannot read " + path.string() + ": " +
            std::error_code(errno, std::generic_category()).message()
        );
    }

    HugeTlbInfo info;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream fields(line);
        std::string name;
        uint64_t value = 0;
        if (!(fields >> name >> value)) {
            continue;
        }

        if (name == "HugePages_Total:") {
            info.total = value;
        } else if (name == "HugePages_Free:") {
            info.free = value;
        } else if (name == "HugePages_Rsvd:") {
            info.reserved = value;
        } else if (name == "Hugepagesize:") {
            info.page_size_kib = value;
        }
    }

    if (!info.total || !info.free || !info.page_size_kib) {
        return std::unexpected(
            "missing HugePages_Total, HugePages_Free, or Hugepagesize in " +
            path.string()
        );
    }
    return info;
}

std::expected<void, std::string> check_thp_madvise(
    const PageSystemPaths& paths
) {
    auto global_mode = read_active_mode(paths.thp_enabled);
    if (!global_mode) {
        return std::unexpected(global_mode.error());
    }
    if (*global_mode != "madvise") {
        return std::unexpected(
            "THP preflight failed: " + paths.thp_enabled.string() +
            " is '" + *global_mode + "'; expected 'madvise'. Set it with: " +
            "echo madvise | sudo tee " + paths.thp_enabled.string()
        );
    }

    std::error_code exists_error;
    const bool has_2m_policy = std::filesystem::exists(
        paths.thp_2m_enabled, exists_error
    );
    if (exists_error) {
        return std::unexpected(
            "cannot inspect " + paths.thp_2m_enabled.string() + ": " +
            exists_error.message()
        );
    }
    if (has_2m_policy) {
        auto mode_2m = read_active_mode(paths.thp_2m_enabled);
        if (!mode_2m) {
            return std::unexpected(mode_2m.error());
        }
        const std::string effective_mode =
            *mode_2m == "inherit" ? *global_mode : *mode_2m;
        if (effective_mode != "madvise") {
            return std::unexpected(
                "THP preflight failed: the effective 2 MiB THP mode from " +
                paths.thp_2m_enabled.string() + " is '" + effective_mode +
                "'; expected 'madvise'"
            );
        }
    }

    auto defrag_mode = read_active_mode(paths.thp_defrag);
    if (!defrag_mode) {
        return std::unexpected(defrag_mode.error());
    }
    if (*defrag_mode != "madvise") {
        return std::unexpected(
            "THP preflight failed: " + paths.thp_defrag.string() +
            " is '" + *defrag_mode + "'; expected 'madvise'. Set it with: " +
            "echo madvise | sudo tee " + paths.thp_defrag.string()
        );
    }

    auto pmd_size = read_uint64(paths.thp_pmd_size);
    if (!pmd_size) {
        return std::unexpected(pmd_size.error());
    }
    if (*pmd_size != kHugePageBytes) {
        return std::unexpected(
            "THP preflight failed: " + paths.thp_pmd_size.string() + " is " +
            std::to_string(*pmd_size) + "; expected " +
            std::to_string(kHugePageBytes) + " bytes"
        );
    }

    ULOG(INFO) << "Page-system preflight: THP mode=madvise, "
               << "2 MiB policy=madvise, defrag=madvise";
    return {};
}

std::expected<void, std::string> check_hugetlb(
    size_t required_pages,
    const PageSystemPaths& paths
) {
    auto info = read_hugetlb_info(paths.meminfo);
    if (!info) {
        return std::unexpected(info.error());
    }
    if (*info->page_size_kib != kHugePageSizeKiB) {
        return std::unexpected(
            "HugeTLB preflight failed: Hugepagesize is " +
            std::to_string(*info->page_size_kib) +
            " kB; this benchmark requires the default HugeTLB size to be 2048 kB"
        );
    }

    const uint64_t available =
        *info->free > info->reserved ? *info->free - info->reserved : 0;
    if (available < required_pages) {
        const uint64_t missing = required_pages - available;
        uint64_t suggested_total = *info->total;
        if (suggested_total <= std::numeric_limits<uint64_t>::max() - missing) {
            suggested_total += missing;
        }
        return std::unexpected(
            "HugeTLB preflight failed: benchmark peak requires " +
            std::to_string(required_pages) + " free 2 MiB pages, but only " +
            std::to_string(available) + " are available (HugePages_Free=" +
            std::to_string(*info->free) + ", HugePages_Rsvd=" +
            std::to_string(info->reserved) + "). Reserve more pages, for example: " +
            "sudo sysctl -w vm.nr_hugepages=" + std::to_string(suggested_total) +
            ", then recheck " + paths.meminfo.string()
        );
    }

    ULOG(INFO) << "Page-system preflight: HugeTLB required=" << required_pages
               << " pages, available=" << available << " pages, page_size=2 MiB";
    return {};
}

}  // namespace

std::expected<void, std::string> PageSystemRequirements::add_case(
    std::span<const PageSystemRequirement> requirements
) {
    if (requirements.empty()) {
        return {};
    }

    requires_thp_madvise_ = true;
    size_t case_hugetlb_pages = 0;
    for (const auto& requirement : requirements) {
        if (requirement.bytes_per_mapping == 0 ||
            requirement.concurrent_mappings == 0) {
            return std::unexpected(
                "page-system requirement has a zero mapping size or count"
            );
        }
        if (requirement.page_size != binding::PageSize::HugePage) {
            continue;
        }

        const size_t pages_per_mapping =
            requirement.bytes_per_mapping / kHugePageBytes +
            (requirement.bytes_per_mapping % kHugePageBytes != 0);
        if (pages_per_mapping >
            std::numeric_limits<size_t>::max() / requirement.concurrent_mappings) {
            return std::unexpected("HugeTLB page requirement overflow");
        }
        const size_t mapping_pages =
            pages_per_mapping * requirement.concurrent_mappings;
        if (case_hugetlb_pages >
            std::numeric_limits<size_t>::max() - mapping_pages) {
            return std::unexpected("HugeTLB page requirement overflow");
        }
        case_hugetlb_pages += mapping_pages;
    }

    required_hugetlb_pages_ = std::max(
        required_hugetlb_pages_, case_hugetlb_pages
    );
    return {};
}

std::expected<void, std::string> check_page_system_requirements(
    const PageSystemRequirements& requirements,
    const PageSystemPaths& paths
) {
    if (requirements.empty()) {
        return {};
    }

    if (requirements.requires_thp_madvise()) {
        auto result = check_thp_madvise(paths);
        if (!result) {
            return result;
        }
    }
    if (requirements.required_hugetlb_pages() > 0) {
        auto result = check_hugetlb(
            requirements.required_hugetlb_pages(), paths
        );
        if (!result) {
            return result;
        }
    }
    return {};
}

}  // namespace umsh::tools::benchmark
