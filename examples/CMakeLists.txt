# tools/CMakeLists.txt
# Discover and add all UMSH tools

# Include the add_umsh_tool helper function
include(AddUmshTools)
include(AddUmshOcl)

umsh_setup_tool_dependencies()

# Add common tools library first (required by all tools)
add_subdirectory(common)

# Add subdirectories for each category
add_subdirectory(custom)
add_subdirectory(correctness_tests)
add_subdirectory(benchmarks)
