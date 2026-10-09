# tools/correctness/CMakeLists.txt
# Correctness testing tools

if(UMSH_BACKEND STREQUAL "Intel")
    add_subdirectory(intel)
endif()

if(UMSH_BACKEND STREQUAL "CUDA")
    add_subdirectory(cuda)
endif()

install(
    PROGRAMS run_policy_matrix.py
    DESTINATION bin
    RENAME umsh_run_policy_matrix
)

install(
    FILES README.md
    DESTINATION share/umsh/correctness_tests
)
