# tools/performance/CMakeLists.txt
# Performance benchmarking tools

if(UMSH_BACKEND STREQUAL "Intel")
    add_subdirectory(intel)
endif()

if(UMSH_BACKEND STREQUAL "CUDA")
    add_subdirectory(cuda)
endif()