#include <umsh/core/accessor.hpp>

#include <cstddef>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

struct FakeCore {
    int invalidations = 0;
    int flushes = 0;
    std::size_t last_flush_size = 0;

    void invalidate_for_read(void*, std::size_t, umsh::access::FlushScope) {
        ++invalidations;
    }

    void flush_for_write(void*, std::size_t size,
                         umsh::access::FlushScope) {
        ++flushes;
        last_flush_size = size;
    }
};

int failures = 0;

void expect(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

struct Fixture {
    int cells[4] = {1, 2, 3, 4};
    FakeCore core;
    umsh::SharedMemory memory;
    umsh::MemoryAccessor<int, FakeCore> accessor;

    Fixture()
        : memory{
              .host_ptr = cells,
              .size = sizeof(cells),
              .aligned_size = sizeof(cells),
          },
          accessor(memory, core, umsh::access::AccessMethod::Flush,
                   umsh::access::FlushScope::FlushFine) {}
};

void test_nested_scope_restores_outer_state() {
    Fixture fixture;
    {
        auto outer = fixture.accessor.batch_scope(umsh::BatchMode::RW);
        {
            auto inner = fixture.accessor.batch_scope(umsh::BatchMode::RO);
            const volatile int value = fixture.accessor[0];
            (void)value;
        }
        expect(fixture.core.invalidations == 2,
               "each nested scope invalidates once on entry");
        expect(fixture.core.flushes == 0,
               "leaving an inner RO scope does not flush");
        fixture.accessor[1] = 7;
        expect(fixture.core.flushes == 0,
               "outer RW scope remains batched after inner scope exits");
        expect(fixture.cells[1] == 7, "outer-scope write is visible");
    }
    expect(fixture.core.flushes == 1,
           "leaving the outer RW scope flushes once");
    expect(fixture.core.last_flush_size == sizeof(fixture.cells),
           "outer-scope flush covers the whole mapping");
}

void test_moved_guard_keeps_batch_active() {
    Fixture fixture;
    {
        auto original =
            std::make_unique<decltype(fixture.accessor)::BatchGuard>(
                fixture.accessor.batch_scope(umsh::BatchMode::RW));
        auto moved =
            std::make_unique<decltype(fixture.accessor)::BatchGuard>(
                std::move(*original));
        original.reset();

        fixture.accessor[2] = 9;
        expect(fixture.cells[2] == 9, "moved-scope write is visible");
        expect(fixture.core.flushes == 0,
               "destroying the moved-from guard leaves the batch active");
        expect(fixture.core.invalidations == 1,
               "moving a guard does not invalidate again");

        moved.reset();
        expect(fixture.core.flushes == 1,
               "destroying the destination guard performs one flush");
    }
}

void test_batch_mode_is_enforced_in_release() {
    Fixture fixture;
    {
        auto read_only = fixture.accessor.batch_scope(umsh::BatchMode::RO);
        bool threw = false;
        try {
            fixture.accessor[0] = 42;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expect(threw, "writing in an RO batch must throw");
        expect(fixture.cells[0] == 1, "rejected RO write leaves data unchanged");
    }
    {
        auto write_only = fixture.accessor.batch_scope(umsh::BatchMode::WO);
        bool threw = false;
        try {
            const volatile int value = fixture.accessor[0];
            (void)value;
        } catch (const std::runtime_error&) {
            threw = true;
        }
        expect(threw, "reading in a WO batch must throw");
    }
}

void test_at_is_always_checked() {
    Fixture fixture;
    fixture.accessor.at(3) = 10;
    expect(fixture.cells[3] == 10, "at() accepts an index in range");

    bool threw = false;
    try {
        (void)fixture.accessor.at(4);
    } catch (const std::out_of_range&) {
        threw = true;
    }
    expect(threw, "at() rejects an out-of-range index");
}

}  // namespace

int main() {
    test_nested_scope_restores_outer_state();
    test_moved_guard_keeps_batch_active();
    test_batch_mode_is_enforced_in_release();
    test_at_is_always_checked();

    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "PASS: memory accessor guards and checked access\n";
    return 0;
}
