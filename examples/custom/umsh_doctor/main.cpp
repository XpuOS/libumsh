#include <umsh/diagnostics/doctor.hpp>

#include <charconv>
#include <cstddef>
#include <iostream>
#include <system_error>
#include <string_view>

namespace {

void print_usage(std::ostream& stream) {
    stream << "usage: umsh_doctor [--json] [--device N] [--probe-size N]\n";
}

template <typename Number>
bool parse_number(std::string_view text, Number& value) {
    const auto* begin = text.data();
    const auto* end = begin + text.size();
    const auto [pointer, error] = std::from_chars(begin, end, value);
    return error == std::errc{} && pointer == end;
}

}  // namespace

int main(int argc, char** argv) {
    bool json = false;
    umsh::diagnostics::DoctorOptions options;

    for (int i = 1; i < argc; ++i) {
        const std::string_view argument = argv[i];
        if (argument == "--json") {
            json = true;
        } else if (argument == "--help" || argument == "-h") {
            print_usage(std::cout);
            return 0;
        } else if (argument == "--device") {
            if (++i == argc || !parse_number(argv[i], options.device_index)) {
                print_usage(std::cerr);
                return 2;
            }
        } else if (argument.starts_with("--device=")) {
            if (!parse_number(argument.substr(9), options.device_index)) {
                print_usage(std::cerr);
                return 2;
            }
        } else if (argument == "--probe-size") {
            if (++i == argc || !parse_number(argv[i], options.probe_size)) {
                print_usage(std::cerr);
                return 2;
            }
        } else if (argument.starts_with("--probe-size=")) {
            if (!parse_number(argument.substr(13), options.probe_size)) {
                print_usage(std::cerr);
                return 2;
            }
        } else {
            std::cerr << "unknown option: " << argument << '\n';
            print_usage(std::cerr);
            return 2;
        }
    }

    const auto report = umsh::diagnostics::run_doctor(options);
    if (json) {
        std::cout << umsh::diagnostics::format_doctor_json(report);
    } else {
        std::cout << umsh::diagnostics::format_doctor_text(report);
    }
    return report.ready() ? 0 : 1;
}
