#include "storage_report.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <string_view>
#include <system_error>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/sysmacros.h>
#include <unistd.h>

namespace umsh::tools::benchmark {
namespace {

namespace fs = std::filesystem;

struct MountInfo {
    bool found = false;
    std::string root;
    std::string target;
    std::string source;
    std::string filesystem;
    std::string mount_options;
    std::string super_options;
    std::string major_minor;
};

struct DeviceInfo {
    std::string name;
    std::string sysfs_path;
    std::string transport;
    std::string vendor;
    std::string model;
    std::string firmware;
    std::string pci_bdf;
    std::string current_link_speed;
    std::string current_link_width;
    std::string max_link_speed;
    std::string max_link_width;
    std::uint64_t logical_block_size = 0;
    std::uint64_t physical_block_size = 0;
    std::uint64_t size_bytes = 0;
    std::optional<bool> rotational;
};

struct DirectIoProbe {
    bool attempted = false;
    bool open_ok = false;
    bool write_ok = false;
    bool read_ok = false;
    bool data_ok = false;
    std::uint64_t memory_alignment = 0;
    std::uint64_t offset_alignment = 0;
    std::uint64_t transfer_size = 0;
    std::string error;

    [[nodiscard]] bool supported() const {
        return attempted && open_ok && write_ok && read_ok && data_ok;
    }
};

struct BlockTopology {
    std::vector<DeviceInfo> leaves;
    std::vector<std::string> stack;
    bool has_virtual_layer = false;
};

struct TestFileInfo {
    bool exists = false;
    bool regular = false;
    std::uint64_t size_bytes = 0;
    std::uint64_t allocated_bytes = 0;
};

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n\0", 0);
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n\0");
    return value.substr(first, last - first + 1);
}

std::string read_text(const fs::path& path) {
    std::ifstream stream(path);
    if (!stream) return {};
    std::ostringstream output;
    output << stream.rdbuf();
    return trim(output.str());
}

std::string decode_mount_field(std::string_view input) {
    std::string output;
    output.reserve(input.size());
    for (std::size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '\\' && i + 3 < input.size() &&
            input[i + 1] >= '0' && input[i + 1] <= '7' &&
            input[i + 2] >= '0' && input[i + 2] <= '7' &&
            input[i + 3] >= '0' && input[i + 3] <= '7') {
            const int value = (input[i + 1] - '0') * 64 +
                              (input[i + 2] - '0') * 8 +
                              (input[i + 3] - '0');
            output.push_back(static_cast<char>(value));
            i += 3;
        } else {
            output.push_back(input[i]);
        }
    }
    return output;
}

bool path_is_within(std::string_view path, std::string_view mountpoint) {
    if (mountpoint == "/") return !path.empty() && path.front() == '/';
    if (path == mountpoint) return true;
    return path.size() > mountpoint.size() &&
           path.starts_with(mountpoint) && path[mountpoint.size()] == '/';
}

MountInfo find_mount(const fs::path& path) {
    std::ifstream stream("/proc/self/mountinfo");
    MountInfo best;
    std::string line;
    const std::string resolved = path.string();
    while (std::getline(stream, line)) {
        std::istringstream parser(line);
        std::vector<std::string> fields;
        for (std::string field; parser >> field;) fields.push_back(field);
        const auto separator =
            std::find(fields.begin(), fields.end(), std::string("-"));
        if (fields.size() < 7 || separator == fields.end()) continue;
        const std::size_t dash = static_cast<std::size_t>(
            std::distance(fields.begin(), separator));
        if (dash + 3 >= fields.size()) continue;

        MountInfo candidate;
        candidate.found = true;
        candidate.major_minor = fields[2];
        candidate.root = decode_mount_field(fields[3]);
        candidate.target = decode_mount_field(fields[4]);
        candidate.mount_options = fields[5];
        candidate.filesystem = fields[dash + 1];
        candidate.source = decode_mount_field(fields[dash + 2]);
        candidate.super_options = fields[dash + 3];
        if (!path_is_within(resolved, candidate.target)) continue;
        if (!best.found || candidate.target.size() > best.target.size()) {
            best = std::move(candidate);
        }
    }
    return best;
}

std::expected<fs::path, std::string> resolve_test_file(
    const fs::path& requested
) {
    if (requested.empty()) return std::unexpected("test file path is empty");
    std::error_code error;
    fs::path absolute = fs::absolute(requested, error);
    if (error) {
        return std::unexpected("cannot make test file path absolute: " +
                               error.message());
    }
    absolute = absolute.lexically_normal();
    const fs::file_status link_status = fs::symlink_status(absolute, error);
    if (error && error != std::errc::no_such_file_or_directory) {
        return std::unexpected("cannot inspect test file link " +
                               absolute.string() + ": " + error.message());
    }
    error.clear();
    const bool target_exists = fs::exists(absolute, error);
    if (error) {
        return std::unexpected("cannot inspect test file target " +
                               absolute.string() + ": " + error.message());
    }
    if (fs::is_symlink(link_status) && !target_exists) {
        return std::unexpected("test file is a dangling symbolic link: " +
                               absolute.string());
    }
    if (target_exists) {
        const fs::path canonical_file = fs::canonical(absolute, error);
        if (error) {
            return std::unexpected("cannot canonicalize existing test file " +
                                   absolute.string() + ": " + error.message());
        }
        if (!fs::is_regular_file(canonical_file, error) || error) {
            return std::unexpected("existing test file is not a regular file: " +
                                   canonical_file.string());
        }
        return canonical_file;
    }
    fs::path parent = absolute.parent_path();
    if (parent.empty()) parent = fs::current_path(error);
    if (error) {
        return std::unexpected("cannot resolve current directory: " +
                               error.message());
    }
    fs::create_directories(parent, error);
    if (error) {
        return std::unexpected("cannot create test file directory " +
                               parent.string() + ": " + error.message());
    }
    const fs::path canonical_parent = fs::canonical(parent, error);
    if (error) {
        return std::unexpected("cannot canonicalize test file directory " +
                               parent.string() + ": " + error.message());
    }
    return canonical_parent / absolute.filename();
}

std::optional<std::uint64_t> parse_u64(const std::string& value) {
    if (value.empty()) return std::nullopt;
    try {
        std::size_t parsed = 0;
        const auto result = std::stoull(value, &parsed, 10);
        if (parsed != value.size()) return std::nullopt;
        return result;
    } catch (...) {
        return std::nullopt;
    }
}

std::string detect_transport(const std::string& name,
                             const fs::path& canonical_path) {
    const std::string path = canonical_path.string();
    if (name.starts_with("nvme") || path.find("/nvme/") != std::string::npos) {
        return "nvme";
    }
    if (name.starts_with("mmcblk") || path.find("/mmc") != std::string::npos) {
        return "mmc";
    }
    if (path.find("/usb") != std::string::npos) return "usb";
    if (path.find("/ata") != std::string::npos) return "sata";
    if (name.starts_with("vd")) return "virtio";
    if (name.starts_with("xvd")) return "xen";
    if (name.starts_with("sd")) return "scsi";
    return "unknown";
}

std::string find_pci_bdf(const fs::path& path) {
    static const std::regex pattern(
        R"(^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[[:xdigit:]]$)"
    );
    std::string result;
    for (const auto& component : path) {
        const std::string token = component.string();
        if (std::regex_match(token, pattern)) result = token;
    }
    return result;
}

std::string nvme_controller(const std::string& name) {
    static const std::regex pattern(R"(^(nvme[0-9]+)n[0-9]+.*$)");
    std::smatch match;
    if (std::regex_match(name, match, pattern)) return match[1].str();
    return {};
}

int pcie_generation(std::string_view speed) {
    if (speed.starts_with("64")) return 6;
    if (speed.starts_with("32")) return 5;
    if (speed.starts_with("16")) return 4;
    if (speed.starts_with("8")) return 3;
    if (speed.starts_with("5")) return 2;
    if (speed.starts_with("2.5")) return 1;
    return 0;
}

DeviceInfo inspect_device(const std::string& name) {
    DeviceInfo result;
    result.name = name;
    const fs::path class_path = fs::path("/sys/class/block") / name;
    std::error_code error;
    const fs::path canonical_path = fs::canonical(class_path, error);
    if (!error) {
        result.sysfs_path = canonical_path.string();
        result.transport = detect_transport(name, canonical_path);
        result.pci_bdf = find_pci_bdf(canonical_path);
    } else {
        result.transport = detect_transport(name, class_path);
    }

    result.vendor = read_text(class_path / "device/vendor");
    result.model = read_text(class_path / "device/model");
    result.firmware = read_text(class_path / "device/rev");
    const std::string controller = nvme_controller(name);
    if (!controller.empty()) {
        const fs::path nvme_path = fs::path("/sys/class/nvme") / controller;
        const std::string model = read_text(nvme_path / "model");
        const std::string firmware = read_text(nvme_path / "firmware_rev");
        if (!model.empty()) result.model = model;
        if (!firmware.empty()) result.firmware = firmware;
    }

    if (const auto sectors = parse_u64(read_text(class_path / "size"))) {
        result.size_bytes = *sectors * 512ULL;
    }
    if (const auto rotational =
            parse_u64(read_text(class_path / "queue/rotational"))) {
        result.rotational = *rotational != 0;
    }
    if (const auto logical =
            parse_u64(read_text(class_path / "queue/logical_block_size"))) {
        result.logical_block_size = *logical;
    }
    if (const auto physical =
            parse_u64(read_text(class_path / "queue/physical_block_size"))) {
        result.physical_block_size = *physical;
    }

    if (!result.pci_bdf.empty()) {
        const fs::path pci = fs::path("/sys/bus/pci/devices") / result.pci_bdf;
        result.current_link_speed = read_text(pci / "current_link_speed");
        result.current_link_width = read_text(pci / "current_link_width");
        result.max_link_speed = read_text(pci / "max_link_speed");
        result.max_link_width = read_text(pci / "max_link_width");
    }
    return result;
}

void collect_leaf_names(const std::string& name, std::set<std::string>& visited,
                        std::set<std::string>& leaves) {
    if (name.empty() || !visited.insert(name).second) return;
    const fs::path class_path = fs::path("/sys/class/block") / name;
    std::error_code error;
    const fs::path slaves = class_path / "slaves";
    bool found_slave = false;
    if (fs::is_directory(slaves, error) && !error) {
        for (const auto& entry : fs::directory_iterator(slaves, error)) {
            if (error) break;
            found_slave = true;
            collect_leaf_names(entry.path().filename().string(), visited, leaves);
        }
    }
    if (found_slave) return;

    if (fs::exists(class_path / "partition", error) && !error) {
        const fs::path canonical_path = fs::canonical(class_path, error);
        if (!error) {
            const std::string parent = canonical_path.parent_path().filename().string();
            if (!parent.empty() && parent != name) {
                collect_leaf_names(parent, visited, leaves);
                return;
            }
        }
    }
    leaves.insert(name);
}

BlockTopology inspect_block_topology(dev_t device) {
    BlockTopology result;
    const std::string major_minor = std::to_string(major(device)) + ":" +
                                    std::to_string(minor(device));
    std::error_code error;
    const fs::path link = fs::canonical(fs::path("/sys/dev/block") / major_minor,
                                        error);
    if (error) return result;

    std::set<std::string> visited;
    std::set<std::string> leaves;
    collect_leaf_names(link.filename().string(), visited, leaves);
    result.leaves.reserve(leaves.size());
    for (const auto& name : leaves) {
        result.leaves.push_back(inspect_device(name));
    }
    result.stack.assign(visited.begin(), visited.end());
    for (const auto& name : result.stack) {
        const fs::path class_path = fs::path("/sys/class/block") / name;
        const fs::path device_path = fs::canonical(class_path, error);
        if (!error && device_path.string().find("/virtual/block/") !=
                          std::string::npos) {
            result.has_virtual_layer = true;
        }
        error.clear();
    }
    return result;
}

bool is_memory_filesystem(std::string_view type) {
    static constexpr std::array<std::string_view, 4> types = {
        "tmpfs", "ramfs", "hugetlbfs", "devtmpfs"
    };
    return std::ranges::find(types, type) != types.end();
}

bool is_network_filesystem(std::string_view type) {
    static constexpr std::array<std::string_view, 7> types = {
        "nfs", "nfs4", "cifs", "smb3", "9p", "ceph", "fuse.sshfs"
    };
    return std::ranges::find(types, type) != types.end();
}

bool is_physical_ssd(const std::vector<DeviceInfo>& devices) {
    if (devices.size() != 1) return false;
    static constexpr std::array<std::string_view, 5> accepted_transports = {
        "nvme", "sata", "sas", "scsi", "usb"
    };
    return std::ranges::all_of(devices, [](const DeviceInfo& device) {
        return device.rotational.has_value() && !*device.rotational &&
               std::ranges::find(accepted_transports, device.transport) !=
                   accepted_transports.end();
    });
}

bool has_ssd_device_evidence(const std::vector<DeviceInfo>& devices) {
    if (devices.size() != 1) return false;
    const auto& device = devices.front();
    return device.transport == "nvme" && !device.model.empty() &&
           !device.firmware.empty() && !device.pci_bdf.empty() &&
           !device.current_link_speed.empty() &&
           !device.current_link_width.empty();
}

std::uint64_t next_power_of_two(std::uint64_t value) {
    value = std::max<std::uint64_t>(value, sizeof(void*));
    std::uint64_t result = 1;
    while (result < value && result < (1ULL << 30)) result <<= 1;
    return result;
}

DirectIoProbe probe_direct_io(const fs::path& directory,
                              std::uint64_t requested_transfer_size) {
    DirectIoProbe result;
    result.attempted = true;
#ifndef O_DIRECT
    result.error = "O_DIRECT is unavailable at build time";
    return result;
#else
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path probe_path = directory /
        (".umsh-odirect-probe-" + std::to_string(getpid()) + "-" +
         std::to_string(nonce));
    const int fd = open(probe_path.c_str(),
                        O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC | O_DIRECT,
                        S_IRUSR | S_IWUSR);
    if (fd < 0) {
        result.error = std::error_code(errno, std::generic_category()).message();
        return result;
    }
    result.open_ok = true;

#if defined(STATX_DIOALIGN)
    struct statx info {};
    if (statx(fd, "", AT_EMPTY_PATH | AT_STATX_SYNC_AS_STAT,
              STATX_DIOALIGN, &info) == 0 &&
        (info.stx_mask & STATX_DIOALIGN) != 0) {
        result.memory_alignment = info.stx_dio_mem_align;
        result.offset_alignment = info.stx_dio_offset_align;
    }
#endif
    if (result.memory_alignment == 0) result.memory_alignment = 4096;
    if (result.offset_alignment == 0) result.offset_alignment = 4096;
    const std::uint64_t allocation_alignment =
        next_power_of_two(result.memory_alignment);
    result.transfer_size = requested_transfer_size != 0
        ? requested_transfer_size
        : std::lcm<std::uint64_t>(
              std::max<std::uint64_t>(result.offset_alignment, 512), 4096);
    if (allocation_alignment > (1ULL << 20) ||
        result.transfer_size > (1ULL << 20)) {
        result.error = "reported O_DIRECT alignment exceeds 1 MiB";
        close(fd);
        unlink(probe_path.c_str());
        return result;
    }

    void* write_buffer = nullptr;
    void* read_buffer = nullptr;
    const int write_alloc = posix_memalign(
        &write_buffer, allocation_alignment, result.transfer_size
    );
    const int read_alloc = posix_memalign(
        &read_buffer, allocation_alignment, result.transfer_size
    );
    if (write_alloc != 0 || read_alloc != 0) {
        result.error = "aligned buffer allocation failed";
    } else {
        auto* bytes = static_cast<unsigned char*>(write_buffer);
        for (std::uint64_t i = 0; i < result.transfer_size; ++i) {
            bytes[i] = static_cast<unsigned char>((i * 131U + 17U) & 0xffU);
        }
        std::memset(read_buffer, 0, result.transfer_size);
        const ssize_t written = pwrite(fd, write_buffer, result.transfer_size, 0);
        result.write_ok = written == static_cast<ssize_t>(result.transfer_size);
        if (!result.write_ok) {
            result.error = written < 0
                ? std::error_code(errno, std::generic_category()).message()
                : "short O_DIRECT write";
        } else if (fsync(fd) != 0) {
            result.error = std::error_code(errno, std::generic_category()).message();
        } else {
            const ssize_t count = pread(fd, read_buffer, result.transfer_size, 0);
            result.read_ok = count == static_cast<ssize_t>(result.transfer_size);
            if (!result.read_ok) {
                result.error = count < 0
                    ? std::error_code(errno, std::generic_category()).message()
                    : "short O_DIRECT read";
            } else {
                result.data_ok =
                    std::memcmp(write_buffer, read_buffer, result.transfer_size) == 0;
                if (!result.data_ok) {
                    result.error = "O_DIRECT probe data mismatch";
                } else {
                    // The successful transfer is authoritative when older libc
                    // headers cannot expose STATX_DIOALIGN.
                    result.offset_alignment = std::gcd(
                        result.offset_alignment, result.transfer_size
                    );
                }
            }
        }
    }
    std::free(write_buffer);
    std::free(read_buffer);
    close(fd);
    unlink(probe_path.c_str());
    return result;
#endif
}

std::string json_escape(std::string_view input) {
    std::ostringstream output;
    for (const unsigned char character : input) {
        switch (character) {
            case '"': output << "\\\""; break;
            case '\\': output << "\\\\"; break;
            case '\b': output << "\\b"; break;
            case '\f': output << "\\f"; break;
            case '\n': output << "\\n"; break;
            case '\r': output << "\\r"; break;
            case '\t': output << "\\t"; break;
            default:
                if (character < 0x20) {
                    output << "\\u" << std::hex << std::setw(4)
                           << std::setfill('0') << static_cast<int>(character)
                           << std::dec;
                } else {
                    output << static_cast<char>(character);
                }
        }
    }
    return output.str();
}

void write_json_string(std::ostream& output, std::string_view value) {
    output << '"' << json_escape(value) << '"';
}

std::string utc_now() {
    const std::time_t value = std::time(nullptr);
    std::tm utc {};
    gmtime_r(&value, &utc);
    std::ostringstream output;
    output << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
    return output.str();
}

std::string hostname() {
    std::array<char, 256> value {};
    if (gethostname(value.data(), value.size() - 1) != 0) return {};
    return value.data();
}

std::expected<void, std::string> emit_report(
    const StorageReportRequest& request,
    const StorageReportSummary& summary,
    const MountInfo& mount,
    const std::vector<DeviceInfo>& devices,
    const BlockTopology& topology,
    const DirectIoProbe& direct_io,
    const TestFileInfo& test_file_info,
    std::uint64_t filesystem_block_size,
    std::uint64_t filesystem_total_bytes
) {
    std::error_code error;
    if (!request.output.parent_path().empty()) {
        fs::create_directories(request.output.parent_path(), error);
        if (error) {
            return std::unexpected("cannot create storage metadata directory: " +
                                   error.message());
        }
    }
    std::ofstream output(request.output, std::ios::out | std::ios::trunc);
    if (!output) {
        return std::unexpected("cannot open storage metadata output " +
                               request.output.string());
    }

    output << "{\n  \"schema_version\": 1,\n  \"collected_at\": ";
    write_json_string(output, utc_now());
    output << ",\n  \"hostname\": ";
    write_json_string(output, hostname());
    output << ",\n  \"benchmark\": {\n    \"backend\": ";
    write_json_string(output, request.backend);
    output << ",\n    \"cache_flush_method\": ";
    write_json_string(output, request.cache_flush_method);
    output << ",\n    \"required_free_bytes\": " << request.required_free_bytes
           << ",\n    \"requested_direct_io_probe_size\": "
           << request.direct_io_probe_size
           << "\n  },\n  \"test_file\": {\n    \"requested\": ";
    write_json_string(output, request.test_file.string());
    output << ",\n    \"resolved\": ";
    write_json_string(output, summary.resolved_test_file.string());
    output << ",\n    \"exists_before\": "
           << (test_file_info.exists ? "true" : "false")
           << ",\n    \"regular_file\": "
           << (test_file_info.regular ? "true" : "false")
           << ",\n    \"fully_allocated\": "
           << (test_file_info.exists && test_file_info.regular &&
                       test_file_info.size_bytes != 0 &&
                       test_file_info.allocated_bytes >= test_file_info.size_bytes
                   ? "true" : "false")
           << ",\n    \"size_bytes_before\": " << test_file_info.size_bytes
           << ",\n    \"allocated_bytes_before\": "
           << test_file_info.allocated_bytes;
    output << "\n  },\n  \"mount\": {\n    \"target\": ";
    write_json_string(output, mount.target);
    output << ",\n    \"root\": ";
    write_json_string(output, mount.root);
    output << ",\n    \"source\": ";
    write_json_string(output, mount.source);
    output << ",\n    \"major_minor\": ";
    write_json_string(output, mount.major_minor);
    output << ",\n    \"filesystem\": ";
    write_json_string(output, mount.filesystem);
    output << ",\n    \"mount_options\": ";
    write_json_string(output, mount.mount_options);
    output << ",\n    \"super_options\": ";
    write_json_string(output, mount.super_options);
    output << ",\n    \"block_size\": " << filesystem_block_size
           << ",\n    \"total_bytes\": " << filesystem_total_bytes
           << ",\n    \"available_bytes\": " << summary.available_bytes
           << ",\n    \"benchmark_capacity_bytes\": "
           << summary.benchmark_capacity_bytes
           << "\n  },\n  \"leaf_devices\": [";
    for (std::size_t i = 0; i < devices.size(); ++i) {
        const auto& device = devices[i];
        output << (i == 0 ? "\n" : ",\n") << "    {\n      \"name\": ";
        write_json_string(output, device.name);
        output << ",\n      \"sysfs_path\": ";
        write_json_string(output, device.sysfs_path);
        output << ",\n      \"transport\": ";
        write_json_string(output, device.transport);
        output << ",\n      \"vendor\": ";
        write_json_string(output, device.vendor);
        output << ",\n      \"model\": ";
        write_json_string(output, device.model);
        output << ",\n      \"firmware\": ";
        write_json_string(output, device.firmware);
        output << ",\n      \"size_bytes\": " << device.size_bytes
               << ",\n      \"logical_block_size\": "
               << device.logical_block_size
               << ",\n      \"physical_block_size\": "
               << device.physical_block_size
               << ",\n      \"rotational\": ";
        if (device.rotational.has_value()) {
            output << (*device.rotational ? "true" : "false");
        } else {
            output << "null";
        }
        output << ",\n      \"pci_bdf\": ";
        write_json_string(output, device.pci_bdf);
        output << ",\n      \"current_link_speed\": ";
        write_json_string(output, device.current_link_speed);
        output << ",\n      \"current_pcie_generation\": "
               << pcie_generation(device.current_link_speed);
        output << ",\n      \"current_link_width\": ";
        write_json_string(output, device.current_link_width);
        output << ",\n      \"max_link_speed\": ";
        write_json_string(output, device.max_link_speed);
        output << ",\n      \"max_pcie_generation\": "
               << pcie_generation(device.max_link_speed);
        output << ",\n      \"max_link_width\": ";
        write_json_string(output, device.max_link_width);
        output << "\n    }";
    }
    if (!devices.empty()) output << '\n';
    output << "  ],\n  \"block_stack\": [";
    for (std::size_t i = 0; i < topology.stack.size(); ++i) {
        if (i != 0) output << ", ";
        write_json_string(output, topology.stack[i]);
    }
    output << "],\n  \"has_virtual_block_layer\": "
           << (topology.has_virtual_layer ? "true" : "false")
           << ",\n  \"primary_device\": ";
    if (devices.size() == 1) {
        const auto& device = devices.front();
        output << "{\n    \"name\": ";
        write_json_string(output, device.name);
        output << ",\n    \"transport\": ";
        write_json_string(output, device.transport);
        output << ",\n    \"vendor\": ";
        write_json_string(output, device.vendor);
        output << ",\n    \"model\": ";
        write_json_string(output, device.model);
        output << ",\n    \"firmware\": ";
        write_json_string(output, device.firmware);
        output << ",\n    \"pci_bdf\": ";
        write_json_string(output, device.pci_bdf);
        output << ",\n    \"current_link_speed\": ";
        write_json_string(output, device.current_link_speed);
        output << ",\n    \"current_pcie_generation\": "
               << pcie_generation(device.current_link_speed)
               << ",\n    \"current_link_width\": ";
        write_json_string(output, device.current_link_width);
        output << ",\n    \"max_link_speed\": ";
        write_json_string(output, device.max_link_speed);
        output << ",\n    \"max_pcie_generation\": "
               << pcie_generation(device.max_link_speed)
               << ",\n    \"max_link_width\": ";
        write_json_string(output, device.max_link_width);
        output << "\n  }";
    } else {
        output << "null";
    }
    output << ",\n  \"direct_io_probe\": {\n"
           << "    \"attempted\": " << (direct_io.attempted ? "true" : "false")
           << ",\n    \"open_ok\": " << (direct_io.open_ok ? "true" : "false")
           << ",\n    \"write_ok\": " << (direct_io.write_ok ? "true" : "false")
           << ",\n    \"read_ok\": " << (direct_io.read_ok ? "true" : "false")
           << ",\n    \"data_ok\": " << (direct_io.data_ok ? "true" : "false")
           << ",\n    \"no_buffered_fallback\": true"
           << ",\n    \"memory_alignment\": " << direct_io.memory_alignment
           << ",\n    \"offset_alignment\": " << direct_io.offset_alignment
           << ",\n    \"transfer_size\": " << direct_io.transfer_size
           << ",\n    \"error\": ";
    write_json_string(output, direct_io.error);
    output << "\n  },\n  \"classification\": {\n"
           << "    \"physical_ssd\": " << (summary.physical_ssd ? "true" : "false")
           << ",\n    \"direct_io_supported\": "
           << (summary.direct_io_supported ? "true" : "false")
           << ",\n    \"ssd_eligible\": "
           << (summary.ssd_eligible ? "true" : "false")
           << ",\n    \"reasons\": [";
    for (std::size_t i = 0; i < summary.reasons.size(); ++i) {
        if (i != 0) output << ", ";
        write_json_string(output, summary.reasons[i]);
    }
    output << "]\n  }\n}\n";
    output.flush();
    if (!output) return std::unexpected("failed to write storage metadata JSON");
    return {};
}

}  // namespace

std::expected<StorageReportSummary, std::string> write_storage_report(
    const StorageReportRequest& request
) {
    if (request.output.empty()) {
        return std::unexpected("storage metadata output path is empty");
    }
    auto resolved = resolve_test_file(request.test_file);
    if (!resolved) return std::unexpected(resolved.error());

    StorageReportSummary summary;
    summary.resolved_test_file = *resolved;
    const fs::path directory = resolved->parent_path();
    const MountInfo mount = find_mount(directory);
    summary.mount_source = mount.source;
    summary.filesystem_type = mount.filesystem;

    struct stat file_stat {};
    TestFileInfo test_file_info;
    if (stat(resolved->c_str(), &file_stat) == 0) {
        test_file_info.exists = true;
        test_file_info.regular = S_ISREG(file_stat.st_mode);
        test_file_info.size_bytes = static_cast<std::uint64_t>(file_stat.st_size);
        test_file_info.allocated_bytes =
            static_cast<std::uint64_t>(file_stat.st_blocks) * 512ULL;
    }
    BlockTopology topology;
    if (stat(directory.c_str(), &file_stat) == 0) {
        topology = inspect_block_topology(file_stat.st_dev);
    } else {
        summary.reasons.push_back("directory_stat_failed");
    }

    std::uint64_t filesystem_block_size = 0;
    std::uint64_t filesystem_total_bytes = 0;
    struct statvfs filesystem_stat {};
    if (statvfs(directory.c_str(), &filesystem_stat) == 0) {
        filesystem_block_size = filesystem_stat.f_frsize;
        filesystem_total_bytes =
            static_cast<std::uint64_t>(filesystem_stat.f_blocks) *
            filesystem_stat.f_frsize;
        summary.available_bytes =
            static_cast<std::uint64_t>(filesystem_stat.f_bavail) *
            filesystem_stat.f_frsize;
    } else {
        summary.reasons.push_back("filesystem_stat_failed");
    }

    const DirectIoProbe direct_io = probe_direct_io(
        directory, request.direct_io_probe_size
    );
    summary.direct_io_supported = direct_io.supported();
    summary.direct_io_memory_alignment = direct_io.memory_alignment;
    summary.direct_io_offset_alignment = direct_io.offset_alignment;
    summary.direct_io_probe_size = direct_io.transfer_size;
    summary.physical_ssd = is_physical_ssd(topology.leaves);
    summary.benchmark_capacity_bytes = summary.available_bytes;
    if (test_file_info.exists && test_file_info.regular) {
        const std::uint64_t remaining =
            std::numeric_limits<std::uint64_t>::max() -
            summary.benchmark_capacity_bytes;
        summary.benchmark_capacity_bytes +=
            std::min(test_file_info.size_bytes, remaining);
    }
    const bool ssd_device_evidence =
        has_ssd_device_evidence(topology.leaves);
    if (!mount.found) summary.reasons.push_back("mount_not_resolved");
    if (is_memory_filesystem(mount.filesystem)) {
        summary.reasons.push_back("memory_filesystem");
    }
    if (is_network_filesystem(mount.filesystem)) {
        summary.reasons.push_back("network_filesystem");
    }
    if (topology.leaves.empty()) {
        summary.reasons.push_back("block_device_not_resolved");
    }
    if (topology.leaves.size() > 1) {
        summary.reasons.push_back("multiple_leaf_devices");
    }
    if (topology.has_virtual_layer) {
        summary.reasons.push_back("virtual_block_layer_present");
    }
    if (!summary.physical_ssd) summary.reasons.push_back("physical_ssd_not_verified");
    if (summary.physical_ssd && topology.leaves.front().transport != "nvme") {
        summary.reasons.push_back("nvme_transport_not_verified");
    }
    if (summary.physical_ssd && !ssd_device_evidence) {
        summary.reasons.push_back("device_identity_or_pcie_link_incomplete");
    }
    if (!summary.direct_io_supported) summary.reasons.push_back("direct_io_probe_failed");
    if (summary.benchmark_capacity_bytes < request.required_free_bytes) {
        summary.reasons.push_back("insufficient_free_space");
    }
    summary.ssd_eligible = mount.found &&
        !is_memory_filesystem(mount.filesystem) &&
        !is_network_filesystem(mount.filesystem) && summary.physical_ssd &&
        !topology.has_virtual_layer && ssd_device_evidence &&
        summary.direct_io_supported &&
        summary.benchmark_capacity_bytes >= request.required_free_bytes;

    auto emitted = emit_report(request, summary, mount, topology.leaves,
                               topology, direct_io, test_file_info,
                               filesystem_block_size, filesystem_total_bytes);
    if (!emitted) return std::unexpected(emitted.error());
    return summary;
}

}  // namespace umsh::tools::benchmark
