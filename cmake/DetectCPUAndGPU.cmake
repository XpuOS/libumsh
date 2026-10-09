# DetectCPUAndGPU.cmake
# This module detects CPU and GPU platforms and sets appropriate compile definitions and variables
# Designed for extensibility to support multiple vendors (Intel, AMD, NVIDIA, ARM, etc.)

# =====================================================================
# CPU Vendor and Model Mapping Tables
# =====================================================================

# Define supported CPU vendors
set(UMSH_SUPPORTED_CPU_VENDORS "Intel" "AMD" "ARM")

# Define Intel CPU models and their codenames
set(UMSH_INTEL_MODELS
    "198,197,181=ARL"
    "188,189=LNL"
    "191,190,186,183=RPL"
    "172,171,170=MTL"
)

# Define AMD CPU models (can be extended)
set(UMSH_AMD_MODELS
    # Format: "model_id=codename"
)

if(CMAKE_CROSSCOMPILING)
    message(FATAL_ERROR
        "UMSH platform detection is native-only. Cross-compilation requires "
        "a future explicit target backend and architecture interface."
    )
endif()

# These values describe one configure pass. Clear stale INTERNAL cache entries
# before probing again so removing a toolkit or reusing a build directory cannot
# leave two backends enabled at once.
foreach(UMSH_DETECTED_STATE
        UMSH_CPU_VENDOR
        UMSH_CPU_MODEL
        IS_INTEL_CPU
        IS_AMD_CPU
        IS_ARM_CPU
        IS_X86_CPU
        UMSH_GPU_INTEL
        UMSH_GPU_CUDA
        UMSH_GPU_AMD
        UMSH_GPU_ARM
        UMSH_REQUIRES_OPENCL
        UMSH_BACKEND)
    unset(${UMSH_DETECTED_STATE})
    unset(${UMSH_DETECTED_STATE} CACHE)
endforeach()

# =====================================================================
# Helper Function: Detect and map CPU model
# =====================================================================
function(umsh_map_cpu_model VENDOR MODEL OUTPUT_VAR)
    set(MAPPED_MODEL "UNKNOWN")
    
    if(VENDOR STREQUAL "Intel")
        foreach(ENTRY ${UMSH_INTEL_MODELS})
            # Split entry by "=" to get model IDs and codename
            if(ENTRY MATCHES "^(.+)=(.+)$")
                set(MODEL_IDS_STR ${CMAKE_MATCH_1})
                set(CODENAME ${CMAKE_MATCH_2})
                
                # Convert comma-separated string to CMake list (using semicolon)
                string(REPLACE "," ";" MODEL_IDS ${MODEL_IDS_STR})
                
                if(MODEL IN_LIST MODEL_IDS)
                    set(MAPPED_MODEL ${CODENAME})
                    break()
                endif()
            endif()
        endforeach()
    elseif(VENDOR STREQUAL "AMD")
        foreach(ENTRY ${UMSH_AMD_MODELS})
            # Split entry by "=" to get model IDs and codename
            if(ENTRY MATCHES "^(.+)=(.+)$")
                set(MODEL_IDS_STR ${CMAKE_MATCH_1})
                set(CODENAME ${CMAKE_MATCH_2})
                
                # Convert comma-separated string to CMake list (using semicolon)
                string(REPLACE "," ";" MODEL_IDS ${MODEL_IDS_STR})
                
                if(MODEL IN_LIST MODEL_IDS)
                    set(MAPPED_MODEL ${CODENAME})
                    break()
                endif()
            endif()
        endforeach()
    endif()
    
    set(${OUTPUT_VAR} ${MAPPED_MODEL} PARENT_SCOPE)
endfunction()

message("====== UMSH CPU and GPU Detection ======")

# =====================================================================
# CPU Detection Section
# =====================================================================

set(GET_CPU_VENDOR_COMMAND "cat /proc/cpuinfo | grep 'vendor_id' | head -n 1 | awk -F'[ \\t]*:[ \\t]*' '{print $2}'")
set(GET_CPU_MODEL_COMMAND "cat /proc/cpuinfo | grep 'model' | head -n 1 | awk -F'[ \\t]*:[ \\t]*' '{print $2}'")

execute_process(
    COMMAND sh -c "${GET_CPU_VENDOR_COMMAND}"
    OUTPUT_VARIABLE CPU_VENDOR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE CMD_RESULT
)

# If vendor_id is not found (common on ARM), try to detect via uname
if(NOT CPU_VENDOR)
    execute_process(
        COMMAND uname -m
        OUTPUT_VARIABLE ARCH
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(ARCH MATCHES "aarch64|arm")
        set(CPU_VENDOR "ARM")
    endif()
endif()

if(CPU_VENDOR)
    message(STATUS "Get CPU vendor: ${CPU_VENDOR}")
    
    # Detect Intel CPU
    if(CPU_VENDOR STREQUAL "GenuineIntel")
        message(STATUS "Intel CPU detected.")
        add_compile_definitions(__UMSH_CPU_INTEL)
        message(STATUS "Defined: __UMSH_CPU_INTEL")
        set(UMSH_CPU_VENDOR "Intel" CACHE INTERNAL "CPU Vendor")
        set(IS_INTEL_CPU TRUE CACHE INTERNAL "Intel CPU detected")
        set(IS_X86_CPU TRUE CACHE INTERNAL "X86 CPU detected")
        
    # Detect AMD CPU
    elseif(CPU_VENDOR STREQUAL "AuthenticAMD")
        message(STATUS "AMD CPU detected.")
        add_compile_definitions(__UMSH_CPU_AMD)
        message(STATUS "Defined: __UMSH_CPU_AMD")
        set(UMSH_CPU_VENDOR "AMD" CACHE INTERNAL "CPU Vendor")
        set(IS_AMD_CPU TRUE CACHE INTERNAL "AMD CPU detected")
        set(IS_X86_CPU TRUE CACHE INTERNAL "X86 CPU detected")
        
    # Detect ARM CPU
    elseif(CPU_VENDOR MATCHES "ARM")
        message(STATUS "ARM CPU detected.")
        add_compile_definitions(__UMSH_CPU_ARM)
        message(STATUS "Defined: __UMSH_CPU_ARM")
        set(UMSH_CPU_VENDOR "ARM" CACHE INTERNAL "CPU Vendor")
        set(IS_ARM_CPU TRUE CACHE INTERNAL "ARM CPU detected")
        
    else()
        message(FATAL_ERROR "Unsupported CPU vendor: ${CPU_VENDOR}. Supported: ${UMSH_SUPPORTED_CPU_VENDORS}")
    endif()
else()
    message(FATAL_ERROR "Failed to detect CPU vendor.")
endif()

# =====================================================================
# CPU Model Detection and Mapping
# =====================================================================

execute_process(
    COMMAND sh -c "${GET_CPU_MODEL_COMMAND}"
    OUTPUT_VARIABLE CPU_MODEL
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE CMD_RESULT
)

if(CMD_RESULT EQUAL 0 AND CPU_MODEL)
    message(STATUS "Get CPU model: ${CPU_MODEL}")
    
    # Map CPU model to codename
    umsh_map_cpu_model("${UMSH_CPU_VENDOR}" "${CPU_MODEL}" CPU_MODEL_CODENAME)
    
    if(NOT CPU_MODEL_CODENAME STREQUAL "UNKNOWN")
        message(STATUS "CPU model mapped to: ${CPU_MODEL_CODENAME}")
        set(UMSH_CPU_MODEL ${CPU_MODEL_CODENAME} CACHE INTERNAL "CPU Model Codename")
        
        # Define CPU-specific macros (uppercase vendor name)
        string(TOUPPER ${UMSH_CPU_VENDOR} UMSH_CPU_VENDOR_UPPER)
        add_compile_definitions(__UMSH_CPU_${UMSH_CPU_VENDOR_UPPER}_${UMSH_CPU_MODEL})
        message(STATUS "Defined: __UMSH_CPU_${UMSH_CPU_VENDOR_UPPER}_${UMSH_CPU_MODEL}")
    else()
        message(STATUS "Unrecognized CPU model: ${CPU_MODEL}. Proceeding without specific optimizations.")
        set(UMSH_CPU_MODEL "GENERIC" CACHE INTERNAL "CPU Model Codename")
    endif()
else()
    message(WARNING "Failed to detect CPU model. Proceeding without CPU model-specific optimizations.")
    set(UMSH_CPU_MODEL "GENERIC" CACHE INTERNAL "CPU Model Codename")
endif()

# =====================================================================
# GPU Detection Section
# =====================================================================

# --------- Intel GPU (Integrated) ---------
if(UMSH_CPU_VENDOR STREQUAL "Intel" AND NOT UMSH_CPU_MODEL STREQUAL "GENERIC")
    message(STATUS "Intel integrated GPU support for ${UMSH_CPU_MODEL}")
    
    # Find OpenCL for Intel GPU
    find_package(OpenCL REQUIRED)
    message(STATUS "OpenCL found: ${OpenCL_VERSION}")
    
    add_compile_definitions(__UMSH_GPU_INTEL)
    message(STATUS "Defined: __UMSH_GPU_INTEL")
    add_compile_definitions(__UMSH_GPU_INTEL_${UMSH_CPU_MODEL})
    message(STATUS "Defined: __UMSH_GPU_INTEL_${UMSH_CPU_MODEL}")
    set(UMSH_GPU_INTEL TRUE CACHE INTERNAL "Intel GPU support")
    set(UMSH_REQUIRES_OPENCL TRUE CACHE INTERNAL "OpenCL library required")
endif()

# --------- AMD GPU (Integrated/Discrete) ---------
if(UMSH_CPU_VENDOR STREQUAL "AMD")
    message(STATUS "AMD GPU support detection (integrated/discrete)")
    # AMD GPU support can be added here
    # set(UMSH_GPU_AMD TRUE CACHE INTERNAL "AMD GPU support")
endif()

# --------- CUDA GPU (NVIDIA) ---------
find_package(CUDAToolkit)
if(CUDAToolkit_FOUND)
    message(STATUS "CUDA (NVIDIA GPU) found: ${CUDA_VERSION}")
    add_compile_definitions(__UMSH_GPU_CUDA)
    set(UMSH_GPU_CUDA TRUE CACHE INTERNAL "CUDA GPU support")

    # If CMAKE_CXX_COMPILER is set, use it as CUDA host compiler
    # to avoid mismatch in flags like -stdlib=libc++.
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND CMAKE_CXX_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER ${CMAKE_CXX_COMPILER})
        message(STATUS "CUDA: Setting CMAKE_CUDA_HOST_COMPILER to ${CMAKE_CUDA_HOST_COMPILER}")
    endif()

    # CUDA 12.2 may not officially support Clang 20, so we allow unsupported compiler.
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(CMAKE_CUDA_EXTENSIONS OFF)

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR
       CMAKE_CUDA_ARCHITECTURES STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES native)
        message(STATUS "CUDA: Using native architecture detection")
    else()
        message(STATUS "CUDA: Using requested architectures: ${CMAKE_CUDA_ARCHITECTURES}")
    endif()

    enable_language(CUDA)

    message(STATUS "Defined: __UMSH_GPU_CUDA")
else()
    message(STATUS "CUDA (NVIDIA GPU) not found.")
endif()

# --------- ARM GPU (Mali, etc.) ---------
# Placeholder for ARM GPU detection
# if(UMSH_CPU_VENDOR STREQUAL "ARM")
#     find_package(ARM_GPU QUIET)
#     if(ARM_GPU_FOUND)
#         add_compile_definitions(__UMSH_GPU_ARM_${ARM_GPU_MODEL})
#         set(UMSH_GPU_ARM TRUE CACHE INTERNAL "ARM GPU support")
#     endif()
# endif()



# =====================================================================
# Backend Selection Based on CPU + GPU Combination
# =====================================================================

if(UMSH_GPU_INTEL AND UMSH_CPU_VENDOR STREQUAL "Intel")
    add_compile_definitions(__UMSH_BACKEND_INTEL)
    set(UMSH_BACKEND "Intel" CACHE INTERNAL "Selected Backend")
    message(STATUS "Backend: __UMSH_BACKEND_INTEL (Intel CPU + Intel GPU)")
elseif(UMSH_GPU_CUDA AND UMSH_CPU_VENDOR STREQUAL "ARM")
    add_compile_definitions(__UMSH_BACKEND_CUDA)
    set(UMSH_BACKEND "CUDA" CACHE INTERNAL "Selected Backend")
    message(STATUS "Backend: __UMSH_BACKEND_CUDA (ARM CPU + CUDA GPU)")
elseif(UMSH_GPU_CUDA AND IS_ARM_CPU)
    add_compile_definitions(__UMSH_BACKEND_CUDA)
    set(UMSH_BACKEND "CUDA" CACHE INTERNAL "Selected Backend")
    message(STATUS "Backend: __UMSH_BACKEND_CUDA (ARM CPU + CUDA GPU)")
elseif(UMSH_GPU_AMD AND UMSH_CPU_VENDOR STREQUAL "AMD")
    add_compile_definitions(__UMSH_BACKEND_ROCM)
    set(UMSH_BACKEND "ROCm" CACHE INTERNAL "Selected Backend")
    message(STATUS "Backend: __UMSH_BACKEND_ROCM (AMD CPU + AMD GPU)")
else()
    message(STATUS "Warning: No recognized backend configuration (CPU: ${UMSH_CPU_VENDOR}, GPU: Intel=${UMSH_GPU_INTEL} CUDA=${UMSH_GPU_CUDA} AMD=${UMSH_GPU_AMD})")
endif()

# =====================================================================
# Compile-time target platform
# =====================================================================

set(
    UMSH_TARGET_PLATFORM "AUTO" CACHE STRING
    "Compile-time UMSH platform: AUTO, RAPTOR, ARROW, LUNAR, METEOR, ORIN, or SPARK"
)
set_property(
    CACHE UMSH_TARGET_PLATFORM PROPERTY STRINGS
    AUTO RAPTOR ARROW LUNAR METEOR ORIN SPARK
)
string(TOUPPER "${UMSH_TARGET_PLATFORM}" UMSH_TARGET_PLATFORM_REQUESTED)

set(UMSH_KNOWN_TARGET_PLATFORMS
    AUTO RAPTOR ARROW LUNAR METEOR ORIN SPARK
)
if(NOT UMSH_TARGET_PLATFORM_REQUESTED IN_LIST UMSH_KNOWN_TARGET_PLATFORMS)
    message(FATAL_ERROR
        "Unknown UMSH_TARGET_PLATFORM='${UMSH_TARGET_PLATFORM}'. "
        "Expected one of: ${UMSH_KNOWN_TARGET_PLATFORMS}"
    )
endif()

set(UMSH_RESOLVED_TARGET_PLATFORM "${UMSH_TARGET_PLATFORM_REQUESTED}")

# Detect the native CUDA product independently of AUTO so an explicit native
# override cannot silently select another platform's compile-time policy.
set(UMSH_DETECTED_CUDA_PLATFORM "UNKNOWN")
if(UMSH_BACKEND STREQUAL "CUDA" AND NOT CMAKE_CROSSCOMPILING)
    set(UMSH_NVIDIA_PLATFORM_MODEL "")
    if(EXISTS "/proc/device-tree/model")
        file(STRINGS "/proc/device-tree/model" UMSH_NVIDIA_PLATFORM_MODEL
             LIMIT_COUNT 1)
    endif()

    if(UMSH_NVIDIA_PLATFORM_MODEL MATCHES "Orin")
        set(UMSH_DETECTED_CUDA_PLATFORM "ORIN")
    else()
        find_program(UMSH_NVIDIA_SMI_EXECUTABLE nvidia-smi)
        if(UMSH_NVIDIA_SMI_EXECUTABLE)
            execute_process(
                COMMAND "${UMSH_NVIDIA_SMI_EXECUTABLE}"
                        --query-gpu=name,compute_cap
                        --format=csv,noheader
                OUTPUT_VARIABLE UMSH_NVIDIA_SMI_IDENTITY
                OUTPUT_STRIP_TRAILING_WHITESPACE
                ERROR_QUIET
            )
        endif()
        string(REPLACE "\n" ";" UMSH_NVIDIA_IDENTITY_LINES
                       "${UMSH_NVIDIA_SMI_IDENTITY}")
        set(UMSH_NVIDIA_PLATFORM_MATCHES "")
        foreach(UMSH_NVIDIA_IDENTITY_LINE IN LISTS
                UMSH_NVIDIA_IDENTITY_LINES)
            if(UMSH_NVIDIA_IDENTITY_LINE MATCHES "GB10" AND
               UMSH_NVIDIA_IDENTITY_LINE MATCHES ",[	 ]*12\\.1")
                list(APPEND UMSH_NVIDIA_PLATFORM_MATCHES "SPARK")
            elseif(UMSH_NVIDIA_IDENTITY_LINE MATCHES "Orin" AND
                   UMSH_NVIDIA_IDENTITY_LINE MATCHES ",[	 ]*8\\.7")
                list(APPEND UMSH_NVIDIA_PLATFORM_MATCHES "ORIN")
            endif()
        endforeach()
        list(REMOVE_DUPLICATES UMSH_NVIDIA_PLATFORM_MATCHES)
        list(LENGTH UMSH_NVIDIA_PLATFORM_MATCHES
             UMSH_NVIDIA_PLATFORM_MATCH_COUNT)
        if(UMSH_NVIDIA_PLATFORM_MATCH_COUNT EQUAL 1)
            list(GET UMSH_NVIDIA_PLATFORM_MATCHES 0
                 UMSH_DETECTED_CUDA_PLATFORM)
        endif()
    endif()
endif()

if(UMSH_TARGET_PLATFORM_REQUESTED STREQUAL "AUTO")
    if(UMSH_BACKEND STREQUAL "Intel")
        if(UMSH_CPU_MODEL STREQUAL "RPL")
            set(UMSH_RESOLVED_TARGET_PLATFORM "RAPTOR")
        elseif(UMSH_CPU_MODEL STREQUAL "ARL")
            set(UMSH_RESOLVED_TARGET_PLATFORM "ARROW")
        elseif(UMSH_CPU_MODEL STREQUAL "LNL")
            set(UMSH_RESOLVED_TARGET_PLATFORM "LUNAR")
        elseif(UMSH_CPU_MODEL STREQUAL "MTL")
            set(UMSH_RESOLVED_TARGET_PLATFORM "METEOR")
        else()
            set(UMSH_RESOLVED_TARGET_PLATFORM "UNKNOWN")
        endif()
    elseif(UMSH_BACKEND STREQUAL "CUDA")
        set(UMSH_RESOLVED_TARGET_PLATFORM "${UMSH_DETECTED_CUDA_PLATFORM}")
    else()
        set(UMSH_RESOLVED_TARGET_PLATFORM "UNKNOWN")
    endif()
endif()

if(UMSH_BACKEND STREQUAL "Intel")
    if(UMSH_CPU_MODEL STREQUAL "RPL")
        set(UMSH_EXPECTED_INTEL_PLATFORM "RAPTOR")
    elseif(UMSH_CPU_MODEL STREQUAL "ARL")
        set(UMSH_EXPECTED_INTEL_PLATFORM "ARROW")
    elseif(UMSH_CPU_MODEL STREQUAL "LNL")
        set(UMSH_EXPECTED_INTEL_PLATFORM "LUNAR")
    elseif(UMSH_CPU_MODEL STREQUAL "MTL")
        set(UMSH_EXPECTED_INTEL_PLATFORM "METEOR")
    endif()
    if(NOT DEFINED UMSH_EXPECTED_INTEL_PLATFORM)
        message(FATAL_ERROR
            "The Intel backend model '${UMSH_CPU_MODEL}' is not mapped to a "
            "UMSH target platform."
        )
    elseif(NOT "${UMSH_RESOLVED_TARGET_PLATFORM}" STREQUAL
               "${UMSH_EXPECTED_INTEL_PLATFORM}")
        message(FATAL_ERROR
            "The Intel backend was configured for ${UMSH_CPU_MODEL}, but "
            "UMSH_TARGET_PLATFORM resolved to "
            "${UMSH_RESOLVED_TARGET_PLATFORM}. The platform macro and "
            "backend GPU-family macro must describe the same target."
        )
    endif()
elseif(UMSH_BACKEND STREQUAL "CUDA" AND NOT
       UMSH_RESOLVED_TARGET_PLATFORM MATCHES "^(ORIN|SPARK|UNKNOWN)$")
    message(FATAL_ERROR
        "The CUDA backend is incompatible with UMSH_TARGET_PLATFORM="
        "${UMSH_RESOLVED_TARGET_PLATFORM}"
    )
elseif(UMSH_BACKEND STREQUAL "CUDA" AND
       NOT UMSH_DETECTED_CUDA_PLATFORM STREQUAL "UNKNOWN" AND
       NOT UMSH_RESOLVED_TARGET_PLATFORM STREQUAL
           UMSH_DETECTED_CUDA_PLATFORM)
    message(FATAL_ERROR
        "The native CUDA device was detected as ${UMSH_DETECTED_CUDA_PLATFORM}, "
        "but UMSH_TARGET_PLATFORM resolved to "
        "${UMSH_RESOLVED_TARGET_PLATFORM}."
    )
elseif(NOT UMSH_BACKEND STREQUAL "Intel" AND
       UMSH_RESOLVED_TARGET_PLATFORM MATCHES
           "^(RAPTOR|ARROW|LUNAR|METEOR)$")
    message(FATAL_ERROR
        "UMSH_TARGET_PLATFORM=${UMSH_RESOLVED_TARGET_PLATFORM} requires the "
        "Intel backend, but the detected backend is '${UMSH_BACKEND}'."
    )
elseif(NOT UMSH_BACKEND STREQUAL "CUDA" AND
       UMSH_RESOLVED_TARGET_PLATFORM MATCHES "^(ORIN|SPARK)$")
    message(FATAL_ERROR
        "UMSH_TARGET_PLATFORM=${UMSH_RESOLVED_TARGET_PLATFORM} requires the "
        "CUDA backend, but the detected backend is '${UMSH_BACKEND}'."
    )
endif()

if(UMSH_RESOLVED_TARGET_PLATFORM STREQUAL "UNKNOWN")
    message(WARNING
        "UMSH could not identify a Table 2 platform. The compile-time "
        "default_config() selector is unavailable; backend-specific low-level "
        "API availability is unchanged."
    )
else()
    add_compile_definitions(
        __UMSH_PLATFORM_${UMSH_RESOLVED_TARGET_PLATFORM}
    )
endif()
set(
    UMSH_RESOLVED_TARGET_PLATFORM "${UMSH_RESOLVED_TARGET_PLATFORM}"
    CACHE INTERNAL "Resolved compile-time UMSH platform" FORCE
)

# Export the backend and target identity with the library. Consumers must use
# the identity of the built library instead of re-detecting their build host.
set(UMSH_PUBLIC_COMPILE_DEFINITIONS "")
if(UMSH_BACKEND STREQUAL "Intel")
    list(APPEND UMSH_PUBLIC_COMPILE_DEFINITIONS
        __UMSH_CPU_INTEL
        __UMSH_GPU_INTEL
        __UMSH_BACKEND_INTEL
        __UMSH_CPU_INTEL_${UMSH_CPU_MODEL}
        __UMSH_GPU_INTEL_${UMSH_CPU_MODEL}
    )
elseif(UMSH_BACKEND STREQUAL "CUDA")
    list(APPEND UMSH_PUBLIC_COMPILE_DEFINITIONS
        __UMSH_CPU_ARM
        __UMSH_GPU_CUDA
        __UMSH_BACKEND_CUDA
    )
elseif(UMSH_BACKEND STREQUAL "ROCm")
    list(APPEND UMSH_PUBLIC_COMPILE_DEFINITIONS
        __UMSH_CPU_AMD
        __UMSH_GPU_AMD
        __UMSH_BACKEND_ROCM
    )
endif()
if(NOT UMSH_RESOLVED_TARGET_PLATFORM STREQUAL "UNKNOWN")
    list(APPEND UMSH_PUBLIC_COMPILE_DEFINITIONS
        __UMSH_PLATFORM_${UMSH_RESOLVED_TARGET_PLATFORM}
    )
endif()

# =====================================================================
# Summary
# =====================================================================

message(STATUS "")
message(STATUS "===== UMSH CPU/GPU Detection Summary =====")
message(STATUS "CPU Vendor: ${UMSH_CPU_VENDOR}")
message(STATUS "CPU Model: ${UMSH_CPU_MODEL}")
if(UMSH_GPU_INTEL)
    message(STATUS "GPU Support: Intel GPU")
endif()
if(UMSH_GPU_CUDA)
    message(STATUS "GPU Support: CUDA (NVIDIA)")
endif()
if(UMSH_GPU_ARM)
    message(STATUS "GPU Support: ARM GPU")
endif()
if(UMSH_GPU_AMD)
    message(STATUS "GPU Support: AMD GPU")
endif()
if(DEFINED UMSH_BACKEND)
    message(STATUS "Backend: ${UMSH_BACKEND}")
endif()
message(STATUS "Compile-time platform: ${UMSH_RESOLVED_TARGET_PLATFORM}")
message(STATUS "==========================================")
message(STATUS "")
