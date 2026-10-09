#pragma once

#ifdef __UMSH_BACKEND_CUDA

#include <umsh/core/core.hpp>
#include <umsh/core/backends/cuda/cpu.cuh>
#include <umsh/core/accessor.hpp>
#include <umsh/utils/arm64_attr_mmap.hpp>

#include <common/cpu_core_manager.hpp>
#include <common/utils/memory.hpp>
#include <common/utils/string.hpp>
#include <common/benchmark/cuda.hpp>

#include <cmath>

class CudaCpuReadExtBenchmark : public CudaBenchmark {
private:
    using AttrMmapManager = umsh::utils::arm64_attr_mmap::AttrMmapManager;
    using PageKind = umsh::utils::arm64_attr_mmap::PageKind;
    using Shareability = umsh::utils::arm64_attr_mmap::Shareability;
    using Attr = umsh::utils::arm64_attr_mmap::Attr;

    CpuCoreManager::ptr m_core_manager;
    AttrMmapManager::ptr m_attrmap_manager;

public:
    enum class ReadType {
        Alone,
        FlushFine,
    };

    static std::string get_read_type_name(ReadType read_type) {
        switch (read_type) {
            case ReadType::Alone: return "Alone";
            case ReadType::FlushFine: return "FlushFine";
            default: return "Unknown";
        }
    }

    struct ReadTest : public CudaBenchmark::TestCase {
        size_t warmup = 0;
        size_t iterations = 0;
        size_t buffer_size = 0;
        ReadType read_type = ReadType::Alone;
        PageKind page_kind = PageKind::Page2M;
        Shareability shareability = Shareability::Inner;
        Attr attr = Attr::WriteBack;
    };

    struct ReadResult : public CudaBenchmark::TestResult {
        ReadTest test;
        double latency_ms = 0;
        double bandwidth_gbs = 0;
        std::string failure_stage;
        std::string error_detail;

        CsvDict to_csv_dict() const override {
            return {
                {"warmup", std::to_string(test.warmup)},
                {"iterations", std::to_string(test.iterations)},
                {"buffer_size", std::to_string(test.buffer_size)},
                {"read_type", get_read_type_name(test.read_type)},
                {"page_kind", umsh::utils::arm64_attr_mmap::get_page_kind_name(test.page_kind)},
                {"shareability", umsh::utils::arm64_attr_mmap::get_shareability_name(test.shareability)},
                {"attr", umsh::utils::arm64_attr_mmap::get_attr_name(test.attr)},
                {"status", status ? "Success" : "Failure"},
                {"failure_stage", failure_stage},
                {"error_detail", error_detail},
                {"latency_ms", std::to_string(latency_ms)},
                {"bandwidth_gbs", std::to_string(bandwidth_gbs)}
            };
        }
    };

    struct Config : public CudaBenchmark::Config {
        int core_id = 1;
        std::string device_path = umsh::utils::arm64_attr_mmap::kAttrmapDevicePath;
    };

    CudaCpuReadExtBenchmark(core::Core<CudaCore>* core, Config config)
        : CudaBenchmark(core, std::move(static_cast<CudaBenchmark::Config&&>(config))),
          m_core_manager(std::make_unique<CpuCoreManager>(config.core_id)) {
        auto manager = AttrMmapManager::create(config.device_path);
        if (!manager) {
            ULOG(FATAL) << "Failed to create arm64_attr_mmap helper: " << manager.error().message();
        }
        m_attrmap_manager = std::move(*manager);
    }

private:
    inline void flush_clear_buffer(SharedMemory* buffer, int pattern) {
        umsh::tools::memory::fill(
            buffer->host_ptr,
            buffer->size,
            static_cast<unsigned char>(pattern),
            buffer->binding.effective.cpu_cache
        );
        m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size,
                                     access::FlushScope::FlushFine);
    }

    double read_alone(SharedMemory* buffer, const ReadTest& test) {
        flush_clear_buffer(buffer, 0);

        long* ptr = static_cast<long*>(buffer->host_ptr);
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        for (int loop = 0; loop < static_cast<int>(test.iterations + test.warmup); ++loop) {
            umsh::tools::memory::fill(
                buffer->host_ptr,
                buffer->size,
                static_cast<unsigned char>(loop),
                buffer->binding.effective.cpu_cache
            );
            m_core->impl_flush_for_write(buffer->host_ptr, buffer->aligned_size, access::FlushScope::FlushFine);

            volatile long dummy = 0;
            auto start = std::chrono::high_resolution_clock::now();
            for (size_t i = 0; i < count; ++i) {
                dummy = ptr[i];
            }
            auto end = std::chrono::high_resolution_clock::now();

            if (loop >= static_cast<int>(test.warmup)) {
                durations += std::chrono::duration<double, std::milli>(end - start).count();
            }
            (void)dummy;
        }

        return durations / test.iterations;
    }

    double read_flush(SharedMemory* buffer, const ReadTest& test) {
        flush_clear_buffer(buffer, 0);

        auto ptr = MemoryAccessor<long, CudaCore>{
            *buffer,
            *m_core,
            umsh::access::AccessMethod::Flush,
            access::FlushScope::FlushFine
        };
        size_t count = buffer->size / sizeof(long);

        double durations = 0.0;
        for (int loop = 0; loop < static_cast<int>(test.iterations + test.warmup); ++loop) {
            umsh::tools::memory::fill(
                buffer->host_ptr,
                buffer->size,
                static_cast<unsigned char>(loop),
                buffer->binding.effective.cpu_cache
            );
            m_core->impl_flush_for_write(buffer->host_ptr,
                                         buffer->aligned_size,
                                         access::FlushScope::FlushFine);

            volatile long dummy = 0;
            auto start = std::chrono::high_resolution_clock::now();
            {
                auto scope = ptr.batch_scope(BatchMode::RO);
                for (size_t i = 0; i < count; ++i) {
                    dummy = ptr[i];
                }
            }
            auto end = std::chrono::high_resolution_clock::now();

            if (loop >= static_cast<int>(test.warmup)) {
                durations += std::chrono::duration<double, std::milli>(end - start).count();
            }
            (void)dummy;
        }

        return durations / test.iterations;
    }

    std::unique_ptr<TestResult> run_case(const UmshBenchmark::TestCase& test_case) override {
        const auto& test = static_cast<const ReadTest&>(test_case);

        ULOG(INFO) << "Test start: Buffer Size=" << format_size(test.buffer_size)
                   << ", Read Type=" << get_read_type_name(test.read_type)
                   << ", Page Kind=" << umsh::utils::arm64_attr_mmap::get_page_kind_name(test.page_kind)
                   << ", Shareability=" << umsh::utils::arm64_attr_mmap::get_shareability_name(test.shareability)
                   << ", Attr=" << umsh::utils::arm64_attr_mmap::get_attr_name(test.attr);

        auto result = std::make_unique<ReadResult>();
        result->test = test;
        bool failed = false;
        auto record_error = [&](std::string stage, std::error_code error) {
            ULOG(ERROR) << stage << " failed: " << error.message();
            if (!failed) {
                result->status = std::unexpected(error);
                result->failure_stage = std::move(stage);
                result->error_detail = error.message();
            } else {
                result->failure_stage += "+" + stage;
                result->error_detail += ";" + stage + ":" + error.message();
            }
            failed = true;
        };

        bool affinity_bound = false;
        bool memory_allocated = false;
        SharedMemory mem;
        double avg_latency = 0;
        double bandwidth_gbs = 0;

        do {
            if (test.buffer_size == 0 || test.iterations == 0) {
                record_error(
                    "validate_test",
                    std::make_error_code(std::errc::invalid_argument));
                break;
            }

            auto affinity_result = m_core_manager->bind();
            if (!affinity_result) {
                record_error("affinity_bind", affinity_result.error());
                break;
            }
            affinity_bound = true;

            auto mapped = m_attrmap_manager->alloc(
                test.buffer_size, test.page_kind, test.shareability, test.attr);
            if (!mapped) {
                record_error("attr_mmap_alloc", mapped.error());
                break;
            }
            memory_allocated = true;

            mem.host_ptr = *mapped;
            mem.size = test.buffer_size;
            mem.aligned_size = m_attrmap_manager->get_size(*mapped);
            const binding::BindOptions options{
                .page_size = umsh::utils::arm64_attr_mmap::to_binding_page_size(test.page_kind),
                .cpu_cache = umsh::utils::arm64_attr_mmap::to_cpu_cache_policy(test.attr),
                .gpu_cache = binding::GpuCachePolicy::RuntimeDefault,
                .coherency = binding::Coherency::OneWayCC,
            };
            mem.binding = {
                .requested = options,
                .effective = options,
                .backing = binding::BackingKind::HostOnly,
                .verification = binding::BindingVerification::DriverVerified,
                .same_backing = false,
            };

            if (test.read_type == ReadType::Alone) {
                avg_latency = read_alone(&mem, test);
            } else {
                avg_latency = read_flush(&mem, test);
            }
            bandwidth_gbs =
                (static_cast<double>(test.buffer_size) /
                 (1024.0 * 1024.0 * 1024.0)) /
                (avg_latency / 1000.0);
            if (!(avg_latency > 0.0) || !std::isfinite(avg_latency) ||
                !std::isfinite(bandwidth_gbs)) {
                record_error(
                    "validate_measurement",
                    std::make_error_code(std::errc::result_out_of_range));
            }
        } while (false);

        if (memory_allocated) {
            auto free_result = m_attrmap_manager->free(mem.host_ptr);
            if (!free_result) {
                record_error("attr_mmap_free", free_result.error());
            }
        }
        if (affinity_bound) {
            auto affinity_result = m_core_manager->unbind();
            if (!affinity_result) {
                record_error("affinity_unbind", affinity_result.error());
            }
        }

        if (!failed) {
            result->latency_ms = avg_latency;
            result->bandwidth_gbs = bandwidth_gbs;
            result->status = {};
        }

        ULOG(INFO) << "Result: " << result->latency_ms << " ms, " << result->bandwidth_gbs << " GB/s";
        return result;
    }
};

#endif // __UMSH_BACKEND_CUDA
