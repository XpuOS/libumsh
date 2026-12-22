add_executable(umsh_compile_time_defaults default_config.cpp)
target_link_libraries(umsh_compile_time_defaults PRIVATE umsh)
target_compile_features(umsh_compile_time_defaults PRIVATE cxx_std_23)

add_test(NAME umsh_compile_time_defaults COMMAND umsh_compile_time_defaults)

if(UMSH_BACKEND STREQUAL "Intel")
    add_executable(umsh_intel_initialize_errors intel_initialize_errors.cpp)
    target_link_libraries(umsh_intel_initialize_errors PRIVATE umsh)
    target_compile_features(umsh_intel_initialize_errors PRIVATE cxx_std_23)

    add_test(NAME umsh_intel_initialize_errors COMMAND umsh_intel_initialize_errors)
endif()

if(TARGET umsh_tools_common)
    add_executable(umsh_storage_report storage_report.cpp)
    target_link_libraries(umsh_storage_report PRIVATE umsh_tools_common)
    target_compile_features(umsh_storage_report PRIVATE cxx_std_23)
    add_test(NAME umsh_storage_report COMMAND umsh_storage_report)
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" UMSH_TEST_BUILD_TYPE_UPPER)
set(UMSH_TEST_CXX_FLAGS
    "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${UMSH_TEST_BUILD_TYPE_UPPER}}"
)

function(add_umsh_compile_failure_test NAME CASE_ID EXPECT_REGEX)
    add_test(
        NAME ${NAME}
        COMMAND ${CMAKE_COMMAND}
            -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DCXX_COMPILER_ARG1=${CMAKE_CXX_COMPILER_ARG1}
            -DCXX_COMPILER_TARGET=${CMAKE_CXX_COMPILER_TARGET}
            -DCXX_SYSROOT=${CMAKE_SYSROOT}
            -DCXX_FLAGS=${UMSH_TEST_CXX_FLAGS}
            -DINCLUDE_DIR=${PROJECT_SOURCE_DIR}/include
            -DSOURCE=${CMAKE_CURRENT_SOURCE_DIR}/default_config_compile_fail.cpp
            -DCASE_ID=${CASE_ID}
            -DEXPECT_REGEX=${EXPECT_REGEX}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/expect_compile_failure.cmake
    )
endfunction()

add_umsh_compile_failure_test(
    umsh_defaults_reject_unknown_platform 1
    "UMSH target platform is unknown"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_not_applicable 2
    "has no default profile"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_missing_implementation 3
    "selected read implementation is not registered"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_conflicting_platforms 4
    "multiple UMSH compile-time platforms"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_mismatched_specialization 5
    "plan direction does not match"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_missing_binding 6
    "selected binding is not implemented"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_missing_write 7
    "selected write implementation is not registered"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_not_specified 8
    "has no default profile"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_extension_as_paper 9
    "not sourced from paper Table 2"
)
add_umsh_compile_failure_test(
    umsh_defaults_reject_nonstandard_plan 10
    "must return StaticTransferPlan"
)
