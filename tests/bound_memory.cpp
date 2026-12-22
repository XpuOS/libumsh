#include <umsh/core/bound_memory.hpp>

#include <cstdint>
#include <iostream>
#include <system_error>
#include <type_traits>
#include <utility>

namespace {

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct FakeCore {
    int unbinds = 0;
    void* last_unbound = nullptr;
    std::uintptr_t next_host = 0x1000;
    bool fail_bind = false;
    bool fail_unbind = false;

    umsh::Result<umsh::SharedMemory> bind(
        std::size_t size, const umsh::binding::BindOptions&) {
        if (fail_bind) {
            return std::unexpected(umsh::make_error_code(
                umsh::Error::InvalidConfiguration));
        }
        umsh::SharedMemory memory{};
        memory.host_ptr = reinterpret_cast<void*>(next_host);
        memory.device_ptr = reinterpret_cast<void*>(next_host + 0x100);
        memory.size = size;
        memory.aligned_size = size;
        next_host += 0x2000;
        return memory;
    }

    umsh::Result<void> unbind(umsh::SharedMemory& memory) {
        if (fail_unbind) {
            return std::unexpected(
                std::make_error_code(std::errc::device_or_resource_busy));
        }
        ++unbinds;
        last_unbound = memory.host_ptr;
        memory.host_ptr = nullptr;
        memory.device_ptr = nullptr;
        return {};
    }
};

umsh::binding::BindOptions options() { return {}; }

void test_owner_and_move() {
    FakeCore core;
    auto bound = umsh::core::bind_owned(core, 4096, options());
    if (!bound) {
        expect(false, "bind_owned returns an owner");
        return;
    }
    auto owner = std::move(*bound);
    expect(owner.active(), "new owner is active");
    expect(owner->host_ptr != nullptr, "arrow access exposes the handle");
    expect(owner->size == 4096, "new owner exposes the requested size");
    expect((*owner).aligned_size == 4096, "dereference exposes the handle");

    auto moved = std::move(owner);
    expect(!owner.active(), "moved-from owner is inactive");
    expect(moved.active() && moved->size == 4096,
           "move transfers ownership");
    expect(core.unbinds == 0, "moving does not unbind");
    {
        auto second = std::move(moved);
        expect(!moved.active(), "second move clears the previous owner");
        expect(second.active(), "second move keeps ownership active");
    }
    expect(core.unbinds == 1, "only the final owner unbinds on destruction");
}

void test_close_is_idempotent() {
    FakeCore core;
    auto bound = umsh::core::bind_owned(core, 128, options());
    if (!bound) {
        expect(false, "bind_owned succeeds before explicit close");
        return;
    }
    auto owned = std::move(*bound);
    auto closed = owned.close();
    expect(closed.has_value(), "close returns success");
    expect(!owned.active() && owned->size == 0,
           "close clears the owned handle");
    expect(core.unbinds == 1, "close unbinds once");
    auto again = owned.close();
    expect(again.has_value() && core.unbinds == 1,
           "second close is a no-op");
}

void test_close_failure_can_be_retried() {
    FakeCore core;
    auto bound = umsh::core::bind_owned(core, 128, options());
    if (!bound) return;
    auto owned = std::move(*bound);
    core.fail_unbind = true;
    auto failed = owned.close();
    expect(!failed.has_value(), "close reports an unbind error");
    expect(owned.active(), "failed close keeps ownership on the handle");
    core.fail_unbind = false;
    expect(owned.close().has_value(), "close can be retried after failure");
    expect(!owned.active() && core.unbinds == 1,
           "successful retry releases the handle once");
}

void test_release_returns_raw_handle() {
    FakeCore core;
    auto bound = umsh::core::bind_owned(core, 256, options());
    if (!bound) return;
    auto owned = std::move(*bound);
    void* host = owned->host_ptr;
    auto raw = owned.release();
    expect(!owned.active(), "released owner is inactive");
    expect(raw.host_ptr == host && raw.size == 256,
           "release preserves the raw handle");
    expect(core.unbinds == 0, "released owner does not unbind");
    core.unbind(raw);
    expect(core.unbinds == 1, "caller can unbind a released handle");
}

void test_move_assignment_releases_previous_owner() {
    FakeCore core;
    auto first_bound = umsh::core::bind_owned(core, 64, options());
    auto second_bound = umsh::core::bind_owned(core, 128, options());
    if (!first_bound || !second_bound) return;
    auto first = std::move(*first_bound);
    auto second = std::move(*second_bound);
    void* first_host = first->host_ptr;
    void* second_host = second->host_ptr;
    first = std::move(second);
    expect(core.unbinds == 1 && core.last_unbound == first_host,
           "move assignment unbinds the previous allocation");
    expect(first.active() && first->host_ptr == second_host &&
               first->size == 128,
           "move assignment adopts the new allocation");
    expect(!second.active(), "move-assignment source is inactive");
}

void test_bind_failure_is_propagated() {
    FakeCore core;
    core.fail_bind = true;
    auto owned = umsh::core::bind_owned(core, 64, options());
    expect(!owned.has_value(), "bind failure is propagated");
    expect(core.unbinds == 0, "failed bind creates no owner");
}

}  // namespace

int main() {
    static_assert(!std::is_copy_constructible_v<
                  umsh::core::BoundMemory<FakeCore>>);
    static_assert(!std::is_copy_assignable_v<
                  umsh::core::BoundMemory<FakeCore>>);
    static_assert(std::is_nothrow_move_constructible_v<
                  umsh::core::BoundMemory<FakeCore>>);

    umsh::core::BoundMemory<FakeCore> empty;
    expect(!empty.active(), "default owner is inactive");
    expect(empty.release().host_ptr == nullptr,
           "releasing an empty owner returns an empty handle");

    test_owner_and_move();
    test_close_is_idempotent();
    test_close_failure_can_be_retried();
    test_release_returns_raw_handle();
    test_move_assignment_releases_previous_owner();
    test_bind_failure_is_propagated();

    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "PASS: BoundMemory ownership and cleanup\n";
    return 0;
}
