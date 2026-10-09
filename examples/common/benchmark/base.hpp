#pragma once

#include <algorithm>
#include <map>
#include <fstream>
#include <filesystem>
#include <vector>
#include <umsh/core/core.hpp>

#include <common/benchmark/page_system_check.hpp>

using namespace umsh;
namespace fs = std::filesystem;

using CsvDict = std::map<std::string, std::string>;

template <typename CoreType>
class UmshBenchmark {
public:
    struct TestCase {
        virtual ~TestCase() = default;

        virtual std::vector<umsh::tools::benchmark::PageSystemRequirement>
        page_system_requirements() const {
            return {};
        }
    };

    struct TestResult {
        Result<void> status;
        virtual ~TestResult() = default;
        virtual CsvDict to_csv_dict() const = 0;
    };

    struct Config {
        std::vector<std::unique_ptr<TestCase>> tests;
        fs::path output = "benchmark_results.csv";
    };

    UmshBenchmark(core::Core<CoreType>* core, Config config) : m_core(core->derived_ptr()), m_config(std::move(config)) {}
    
    virtual ~UmshBenchmark() = default;

    [[nodiscard]] bool run() {
        run_page_system_preflight();

        // Open csv file
        m_header_written = false;
        m_output_path = m_config.output;
        if (fs::exists(m_output_path)) {
            fs::remove(m_output_path);
        }
        // Create folders if not exist
        fs::create_directories(m_output_path.parent_path());
        
        m_ofs.open(m_output_path, std::ios::out);
        if (!m_ofs) {
            ULOG(FATAL) << "Failed to open output file: " << m_output_path;
            exit(EXIT_FAILURE);
        }

        execute();

        m_ofs.close();
        ULOG(INFO) << "Benchmark completed. Results saved to " << m_output_path;

        const bool success = std::ranges::all_of(
            m_results, [](const auto& result) { return result->status.has_value(); }
        );
        if (!success) {
            const auto failed = std::ranges::count_if(
                m_results,
                [](const auto& result) { return !result->status.has_value(); }
            );
            ULOG(ERROR) << "Benchmark completed with " << failed
                        << " failed row(s)";
        }
        return success;
    }

    const std::vector<std::unique_ptr<TestResult>>& get_results() const {
        return m_results;
    }

protected:
    void execute() {
        m_results.clear();
        m_results.reserve(m_config.tests.size());
        ULOG(INFO) << "=== Executing Benchmark with " << m_config.tests.size() << " test cases ===";

        for (const auto& test_case : m_config.tests) {
            ULOG(INFO) << "--- Running " << m_results.size() + 1 << "/" << m_config.tests.size() << " ---";
            auto result = run_case(*test_case);
            append_result(*result);
            m_results.push_back(std::move(result));
        }
    }

    virtual std::unique_ptr<TestResult> run_case(const TestCase& test_case) = 0;
    
    CoreType* m_core;
    Config m_config;

    fs::path m_output_path;
    std::ofstream m_ofs;
    bool m_header_written = false;

    void append_result(const TestResult& result) {
        auto dict = result.to_csv_dict();
        dict["status"] = result.status ? "Success" : "Failure";
        dict["error"] = result.status ? "" : result.status.error().message();
        
        // Write header on first result
        if (!m_header_written) {
            for (auto it = dict.begin(); it != dict.end(); ++it) {
                m_ofs << it->first;
                if (std::next(it) != dict.end()) {
                    m_ofs << ",";
                }
            }
            m_ofs << "\n";
            m_header_written = true;
        }
        
        // Store is handled in execute(); here we only write CSV
        for (auto it = dict.begin(); it != dict.end(); ++it) {
            m_ofs << it->second;
            if (std::next(it) != dict.end()) {
                m_ofs << ",";
            }
        }
        m_ofs << "\n";
        // Preserve every completed row if a later device command hangs and
        // the caller has to terminate the process.
        m_ofs.flush();
        if (!m_ofs) {
            ULOG(FATAL) << "Failed to persist benchmark result: "
                        << m_output_path;
        }
    }

private:
    std::vector<std::unique_ptr<TestResult>> m_results;

    void run_page_system_preflight() const {
        umsh::tools::benchmark::PageSystemRequirements requirements;
        for (const auto& test_case : m_config.tests) {
            const auto case_requirements = test_case->page_system_requirements();
            auto result = requirements.add_case(case_requirements);
            if (!result) {
                ULOG(FATAL) << "Invalid benchmark page requirement: "
                            << result.error();
            }
        }

        auto result = umsh::tools::benchmark::check_page_system_requirements(
            requirements
        );
        if (!result) {
            ULOG(FATAL) << result.error();
        }
    }

};
