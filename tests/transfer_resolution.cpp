#include <umsh/core/transfer_resolution.hpp>

#include <iostream>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct FakeCore {
    umsh::policy::PolicyCapability reader{};
    umsh::policy::PolicyCapability writer{};
    mutable int read_calls = 0;
    mutable int write_calls = 0;
    mutable umsh::policy::CapabilityQuery seen_query{};

    umsh::policy::PolicyCapability query_read_policy(
        const umsh::policy::CapabilityQuery& query,
        const umsh::policy::ReadOptions&) const {
        seen_query = query;
        ++read_calls;
        return reader;
    }

    umsh::policy::PolicyCapability query_write_policy(
        const umsh::policy::CapabilityQuery& query,
        const umsh::policy::WriteOptions&) const {
        seen_query = query;
        ++write_calls;
        return writer;
    }
};

umsh::policy::PolicyCapability policy(
    umsh::policy::SupportLevel support, umsh::policy::UnsupportedCause cause,
    const char* id) {
    return {
        .support = support,
        .unsupported_cause = cause,
        .implementation_id = id,
        .detail = {},
    };
}

umsh::core::TransferRequest request() {
    umsh::core::TransferRequest result;
    result.query = {
        .binding = {},
        .backing = umsh::binding::BackingKind::IntelUserptrUsm,
        .same_backing = true,
        .direction = umsh::policy::Direction::CpuToGpu,
        .boundary = umsh::policy::Boundary::IntraKernel,
    };
    return result;
}

void test_supported_pair() {
    FakeCore core;
    core.writer = policy(umsh::policy::SupportLevel::Supported,
                         umsh::policy::UnsupportedCause::None, "writer");
    core.reader = policy(umsh::policy::SupportLevel::Supported,
                         umsh::policy::UnsupportedCause::None, "reader");
    const auto req = request();
    const auto result = umsh::core::resolve_transfer(core, req);
    expect(result.usable(), "supported pair is usable");
    expect(result.writer.implementation_id == "writer",
           "writer capability is returned");
    expect(result.reader.implementation_id == "reader",
           "reader capability is returned");
    expect(core.read_calls == 1 && core.write_calls == 1,
           "both endpoints are queried exactly once");
    expect(core.seen_query.direction == req.query.direction &&
               core.seen_query.boundary == req.query.boundary,
           "query coordinates are forwarded");
}

void test_writer_failure_precedes_reader_failure() {
    FakeCore core;
    core.writer = policy(umsh::policy::SupportLevel::Unsupported,
                         umsh::policy::UnsupportedCause::Binding, "");
    core.reader = policy(umsh::policy::SupportLevel::Unsupported,
                         umsh::policy::UnsupportedCause::Policy, "");
    const auto result = umsh::core::resolve_transfer(core, request());
    expect(!result.usable(), "unavailable endpoints are not usable");
    expect(result.error ==
               umsh::make_error_code(umsh::Error::UnsupportedBinding),
           "writer binding error is reported first");
    expect(result.writer.unsupported_cause ==
               umsh::policy::UnsupportedCause::Binding,
           "writer diagnostic is preserved");
    expect(result.reader.unsupported_cause ==
               umsh::policy::UnsupportedCause::Policy,
           "reader diagnostic is preserved");
}

void test_reader_failure_is_reported() {
    FakeCore core;
    core.writer = policy(umsh::policy::SupportLevel::Supported,
                         umsh::policy::UnsupportedCause::None, "writer");
    core.reader = policy(umsh::policy::SupportLevel::Unsupported,
                         umsh::policy::UnsupportedCause::Implementation, "");
    const auto result = umsh::core::resolve_transfer(core, request());
    expect(result.error ==
               umsh::make_error_code(umsh::Error::UnsupportedImplementation),
           "implementation error is mapped from the reader");
}

void test_experimental_requires_explicit_choice() {
    FakeCore core;
    core.writer = policy(umsh::policy::SupportLevel::Supported,
                         umsh::policy::UnsupportedCause::None, "writer");
    core.reader = policy(umsh::policy::SupportLevel::Experimental,
                         umsh::policy::UnsupportedCause::None, "experimental");
    auto req = request();
    auto result = umsh::core::resolve_transfer(core, req);
    expect(result.error ==
               umsh::make_error_code(umsh::Error::UnsupportedImplementation),
           "experimental endpoint requires explicit selection");

    req.read.implementation.scope = umsh::policy::CooperationScope::Thread;
    result = umsh::core::resolve_transfer(core, req);
    expect(result.usable(), "explicitly selected experimental endpoint is accepted");
}

void test_policy_failure_mapping() {
    FakeCore core;
    core.writer = policy(umsh::policy::SupportLevel::Supported,
                         umsh::policy::UnsupportedCause::None, "writer");
    core.reader = policy(umsh::policy::SupportLevel::Unsupported,
                         umsh::policy::UnsupportedCause::Policy, "");
    const auto result = umsh::core::resolve_transfer(core, request());
    expect(result.error ==
               umsh::make_error_code(umsh::Error::UnsupportedPolicy),
           "policy errors are reported as UnsupportedPolicy");
}

}  // namespace

int main() {
    test_supported_pair();
    test_writer_failure_precedes_reader_failure();
    test_reader_failure_is_reported();
    test_experimental_requires_explicit_choice();
    test_policy_failure_mapping();

    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "PASS: transfer resolution\n";
    return 0;
}
