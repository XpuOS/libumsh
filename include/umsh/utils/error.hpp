#pragma once

#include <expected>
#include <system_error>

#include <umsh/log/log.hpp>

namespace umsh {

enum class Error {
    UnsupportedBinding = 1,
    UnsupportedPolicy,
    UnsupportedImplementation,
    InvalidConfiguration,
    VerificationFailed,
};

class ErrorCategory final : public std::error_category {
public:
    [[nodiscard]] const char* name() const noexcept override {
        return "umsh";
    }

    [[nodiscard]] std::string message(int value) const override {
        switch (static_cast<Error>(value)) {
            case Error::UnsupportedBinding:
                return "unsupported binding";
            case Error::UnsupportedPolicy:
                return "unsupported access policy";
            case Error::UnsupportedImplementation:
                return "unsupported policy implementation";
            case Error::InvalidConfiguration:
                return "invalid UMSH configuration";
            case Error::VerificationFailed:
                return "UMSH verification failed";
            default:
                return "unknown UMSH error";
        }
    }
};

inline const std::error_category& error_category() noexcept {
    static const ErrorCategory category;
    return category;
}

inline std::error_code make_error_code(Error error) noexcept {
    return {static_cast<int>(error), error_category()};
}

template<typename T>
using Result = std::expected<T, std::error_code>;

// Helper for compile-time unwrapping of Result<T> and Result<void>
namespace detail {
    template<typename T>
    inline auto unwrap_result(std::expected<T, std::error_code>&& result) -> T {
        return std::move(*result);
    }
    
    template<>
    inline auto unwrap_result<void>(std::expected<void, std::error_code>&& result) -> void {
        // void specialization - returns nothing
    }
}

}  // namespace umsh

namespace std {
template <>
struct is_error_code_enum<umsh::Error> : true_type {};
}  // namespace std

/**
 * @brief Macro to check Result and unwrap value, or return error
 * Usage: auto core = UMSH_CHECK(umsh::core::create_core());
 * If the result contains an error, logs the error and returns immediately
 * Supports both Result<T> and Result<void>
 */
#define UMSH_CHECK(expr) \
    [&]() { \
        auto __result = (expr); \
        if (!__result) { \
            ULOG(FATAL) << "Check failed at " << __FILE__ << ":" << __LINE__ \
                        << " - " << __result.error().message(); \
            exit(EXIT_FAILURE); \
        } \
        return umsh::detail::unwrap_result(std::move(__result)); \
    }()
