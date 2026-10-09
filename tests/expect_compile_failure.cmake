foreach(REQUIRED_VARIABLE CXX_COMPILER INCLUDE_DIR SOURCE CASE_ID EXPECT_REGEX)
    if(NOT DEFINED ${REQUIRED_VARIABLE})
        message(FATAL_ERROR "missing ${REQUIRED_VARIABLE}")
    endif()
endforeach()

set(COMPILE_COMMAND "${CXX_COMPILER}")
if(CXX_COMPILER_ARG1)
    list(APPEND COMPILE_COMMAND "${CXX_COMPILER_ARG1}")
endif()
if(CXX_COMPILER_TARGET)
    list(APPEND COMPILE_COMMAND "--target=${CXX_COMPILER_TARGET}")
endif()
if(CXX_SYSROOT)
    list(APPEND COMPILE_COMMAND "--sysroot=${CXX_SYSROOT}")
endif()
separate_arguments(CXX_FLAGS_LIST NATIVE_COMMAND "${CXX_FLAGS}")
list(APPEND COMPILE_COMMAND ${CXX_FLAGS_LIST})

execute_process(
    COMMAND
        ${COMPILE_COMMAND}
        -std=c++23
        -fsyntax-only
        -I${INCLUDE_DIR}
        -DUMSH_COMPILE_FAIL_CASE=${CASE_ID}
        "${SOURCE}"
    RESULT_VARIABLE COMPILE_RESULT
    OUTPUT_VARIABLE COMPILE_STDOUT
    ERROR_VARIABLE COMPILE_STDERR
)

if(COMPILE_RESULT EQUAL 0)
    message(FATAL_ERROR
        "case ${CASE_ID} compiled successfully but failure was expected")
endif()

set(COMPILE_LOG "${COMPILE_STDOUT}\n${COMPILE_STDERR}")
if(NOT COMPILE_LOG MATCHES "${EXPECT_REGEX}")
    message(FATAL_ERROR
        "case ${CASE_ID} failed for an unexpected reason:\n${COMPILE_LOG}")
endif()
