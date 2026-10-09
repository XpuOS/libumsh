/**
 * @file core_accessor.cpp
 * @brief Test program for MemoryAccessor functionality
 */

#include "umsh/core/accessor.hpp"
#include <iostream>
#include <umsh/core/core.hpp>

#include <umsh/log/log.hpp>
#include <common/abseil_wrapper.hpp>
#include <absl/flags/flag.h>
#include <absl/flags/parse.h>

using namespace umsh;
using namespace umsh::core;
using namespace umsh::access;
using namespace umsh::binding;

ABSL_FLAG(std::string, log_dir, "./logs", "Directory to store log files");
ABSL_FLAG(bool, alsologtostderr, true, "Log to stderr in addition to files");

/**
 * Example 1: Individual access mode
 * Each read/write triggers a cache line flush
 * Use when: Sparse, occasional memory access with strict coherency requirements
 */
template <typename CoreType>
void example_individual_access(CoreType& core, umsh::SharedMemory& mem) {
    ULOG(INFO) << "=== Individual Access Example ===";
    
    // Create accessor with FLUSH method and FLUSH_FINE scope
    auto accessor = MemoryAccessor<int, CoreType>{
        mem, 
        core,
        AccessMethod::Flush,
        FlushScope::FlushFine
    };
    
    // Each operation triggers flush
    ULOG(INFO) << "Writing accessor[0] = 100...";
    accessor[0] = 100;  // Triggers: write -> clflush
    
    ULOG(INFO) << "Reading accessor[0]...";
    int val = accessor[0];  // Triggers: clflush -> read
    
    ULOG(INFO) << "Read value: " << val;
}

/**
 * Example 2: Batch access mode
 * Flush only at scope entry (invalidate) and exit (flush)
 * Use when: Dense, continuous memory access patterns
 */
template <typename CoreType>
void example_batch_access(CoreType& core, umsh::SharedMemory& mem) {
    ULOG(INFO) << "=== Batch Access Example ===";
    
    // Create accessor with FLUSH method and FLUSH_COARSE scope
    auto accessor = MemoryAccessor<int, CoreType>{
        mem,
        core,
        AccessMethod::Flush,
        FlushScope::FlushCoarse
    };
    
    {
        // Create batch scope
        auto scope = accessor.batch_scope(BatchMode::WO);
        // Entry: Triggers flush_range (invalidate cache)
        
        ULOG(INFO) << "Inside batch scope: writing multiple elements...";
        for (size_t i = 0; i < 10; ++i) {
            accessor[i] = static_cast<int>(i * 10);  // No flush per operation
        }
    }

    {
        auto scope = accessor.batch_scope(BatchMode::RO);  
        ULOG(INFO) << "Inside batch scope: reading elements...";
        for (size_t i = 0; i < 10; ++i) {
            int val = accessor[i];  // No flush per operation
            ULOG(INFO) << "  accessor[" << i << "] = " << val;
        }
        
        // Exit: Triggers flush_range (write back cache)
    }
    
    ULOG(INFO) << "Batch scope ended, all changes are now visible to device";
}

/**
 * Example 3: Normal access mode (no flush)
 * Use when: Memory is coherent or you manage coherency externally
 */
template <typename CoreType>
void example_normal_access(CoreType& core, umsh::SharedMemory& mem) {
    ULOG(INFO) << "=== Normal Access Example ===";
    
    // Create accessor with ALONE method (no flush)
    auto accessor = MemoryAccessor<float, CoreType>{
        mem,
        core,
        AccessMethod::Alone,
        FlushScope::None
    };
    
    // Fast access, no cache operations
    for (size_t i = 0; i < accessor.size(); ++i) {
        accessor[i] = static_cast<float>(i) * 1.5f;
    }
    
    ULOG(INFO) << "Written " << accessor.size() << " elements without flush";
}

/**
 * Example 4: Mixed access patterns
 * Combining individual and batch access in the same workflow
 */
template <typename CoreType>
void example_mixed_pattern(CoreType& core, umsh::SharedMemory& mem) {
    ULOG(INFO) << "=== Mixed Pattern Example ===";
    
    auto accessor = MemoryAccessor<int, CoreType>{
        mem,
        core,
        AccessMethod::Flush,
        FlushScope::FlushCoarse  // Use flush all
    };
    
    // Individual write to initialize
    ULOG(INFO) << "Initializing control value...";
    accessor[0] = 0;  // Flush
    
    // Batch processing of bulk data
    {
        ULOG(INFO) << "Batch processing data region...";
        auto scope = accessor.batch_scope(BatchMode::WO);
        for (size_t i = 1; i < 100; ++i) {
            accessor[i] = static_cast<int>(i);
        }
    }  // Flush on exit
    
    // Individual read of result
    ULOG(INFO) << "Reading result value...";
    int result = accessor[50];  // Flush
    ULOG(INFO) << "Result: " << result;
}

/**
 * Complete workflow example
 * Shows typical usage pattern: allocate -> access -> deallocate
 */
template <typename CoreType>
umsh::Result<void> example_complete_workflow(CoreType& core) {
    ULOG(INFO) << "=== Complete Workflow Example ===";
    auto runtime_coherency = core->runtime_default_coherency();
    if (!runtime_coherency) {
        return std::unexpected(runtime_coherency.error());
    }
    
    // Step 1: Allocate shared memory
    auto mem_result = core->bind(
        1024 * sizeof(int),  // 1024 integers
        umsh::binding::BindOptions{
            .page_size = umsh::binding::PageSize::Default,
            .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
            .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
            .coherency = *runtime_coherency,
        }
    );
    
    if (!mem_result) {
        ULOG(ERROR) << "Failed to allocate memory: " << mem_result.error().message();
        return std::unexpected(mem_result.error());
    }
    
    auto mem = *mem_result;
    ULOG(INFO) << "Allocated " << mem.size << " bytes at " << mem.host_ptr;
    
    // Step 2: Access memory with appropriate pattern
    auto accessor = MemoryAccessor<int, CoreType>{
        mem,
        core,
        AccessMethod::Flush,
        FlushScope::FlushCoarse
    };
    
    {
        auto scope = accessor.batch_scope(BatchMode::WO);
        
        // Initialize with pattern
        for (size_t i = 0; i < accessor.size(); ++i) {
            accessor[i] = static_cast<int>(i * 2);
        }
        
        ULOG(INFO) << "Initialized " << accessor.size() << " elements";
    }
    
    // Step 3: Deallocate
    auto unbind_result = core->unbind(mem);
    if (!unbind_result) {
        ULOG(ERROR) << "Failed to unbind memory: " << unbind_result.error().message();
        return std::unexpected(unbind_result.error());
    }
    
    ULOG(INFO) << "Memory deallocated successfully";
    return {};
}

int main(int argc, char* argv[]) {
    // Parse command-line flags
    absl::ParseCommandLine(argc, argv);

    // Initialize abseil logging with UMSH configuration
    umsh::tools::InitAbslLogging(argc, argv, absl::GetFlag(FLAGS_log_dir), 
                                 absl::GetFlag(FLAGS_alsologtostderr));

    ULOG(INFO) << "Starting MemoryAccessor test program...";
    
    // Step 1: Create Core instance
    auto core_result = umsh::core::create_core();
    if (!core_result) {
        ULOG(ERROR) << "Failed to create Core: " << core_result.error().message();
        return 1;
    }
    
    auto core = std::move(*core_result);
    ULOG(INFO) << "Core created successfully";
    
    // Step 2: Initialize Core with device 0
    auto init_result = core->initialize(0);
    if (!init_result) {
        ULOG(ERROR) << "Failed to initialize Core: " << init_result.error().message();
        return 1;
    }
    
    ULOG(INFO) << "Core initialized with device 0";
    
    // Step 3: Allocate test memory
    auto runtime_coherency = core->runtime_default_coherency();
    if (!runtime_coherency) {
        ULOG(ERROR) << "Failed to query runtime coherency: "
                    << runtime_coherency.error().message();
        return 1;
    }
    auto mem_result = core->bind(
        4096,  // 4KB
        umsh::binding::BindOptions{
            .page_size = umsh::binding::PageSize::Default,
            .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
            .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
            .coherency = *runtime_coherency,
        }
    );
    
    if (!mem_result) {
        ULOG(ERROR) << "Failed to allocate memory: " << mem_result.error().message();
        return 1;
    }
    
    auto mem = *mem_result;
    ULOG(INFO) << "Allocated " << mem.size << " bytes";
    
    // Step 4: Run examples
    std::cout << "\n";
    example_individual_access(core, mem);
    
    std::cout << "\n";
    example_batch_access(core, mem);
    
    std::cout << "\n";
    example_normal_access(core, mem);
    
    std::cout << "\n";
    example_mixed_pattern(core, mem);
    
    // Step 5: Complete workflow example (allocates its own memory)
    std::cout << "\n";
    auto workflow_result = example_complete_workflow(core);
    if (!workflow_result) {
        ULOG(ERROR) << "Workflow example failed";
    }
    
    // Step 6: Cleanup
    std::cout << "\n";
    ULOG(INFO) << "Cleaning up test memory...";
    auto unbind_result = core->unbind(mem);
    if (!unbind_result) {
        ULOG(ERROR) << "Failed to unbind memory: " << unbind_result.error().message();
        return 1;
    }
    
    ULOG(INFO) << "Test completed successfully!";
    return 0;
}
