#pragma once

#include <string>
#include <vector>

namespace umsh::tools::benchmark {

// arguments[0] must be an absolute executable path.
int run_interruptible_process(const std::vector<std::string>& arguments);

}  // namespace umsh::tools::benchmark
