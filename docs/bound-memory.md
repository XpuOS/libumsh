# Bound memory

`<umsh/core/bound_memory.hpp>` (also included by `<umsh/core/core.hpp>`) adds
an optional move-only owner for memory returned by `Core::bind`. The raw
`SharedMemory` API is unchanged.

## Why

Raw bindings rely on every exit path calling `core->unbind(memory)`. An early
return, an exception, or a lost handle can leak the mapping. `BoundMemory`
keeps the binding and its owning core together so the destructor can release
it automatically.

## Bind and use

```cpp
#include <umsh/core/core.hpp>

auto core = UMSH_CHECK(umsh::core::create_core());
UMSH_CHECK(core->initialize(0));

const umsh::binding::BindOptions options{
    .page_size = umsh::binding::PageSize::Default,
    .cpu_cache = umsh::binding::CpuCachePolicy::WriteBack,
    .gpu_cache = umsh::binding::GpuCachePolicy::RuntimeDefault,
    .coherency = umsh::binding::Coherency::RuntimeDefault,
};

auto memory = UMSH_CHECK(umsh::core::bind_owned(*core, 4096, options));
void* host_pointer = memory->host_ptr;
auto& handle = *memory;

// Use host_pointer and handle.device_ptr with the chosen protocol, then let
// memory leave scope, or release explicitly:
if (auto closed = memory.close(); !closed) {
    // close() failed; memory still owns the binding and can be closed again.
}
```

`bind_owned` is a free function so the existing CRTP `Core` interface and
backend classes do not need another member. The owner type is deduced from
the concrete core:

```cpp
umsh::core::BoundMemory<umsh::core::PlatformCore> memory =
    UMSH_CHECK(umsh::core::bind_owned(*core, 4096, options));
```

## Operations

| Operation | Behavior |
| --- | --- |
| `bind_owned(core, size, options)` | Calls `core.bind`. Returns the bind error unchanged or an active `BoundMemory`. |
| `active()` / `operator bool` | Reports whether this object still owns a binding. |
| `get()`, `*owner`, `owner->field` | Accesses the underlying `SharedMemory`. Only dereference an active owner. |
| `close()` | Unbinds through the stored core. Returns `Result<void>`. On success the object becomes inactive. On failure ownership is retained so the call can be retried. Closing an inactive owner succeeds. |
| `release()` | Gives up ownership and returns the raw `SharedMemory`; the caller must eventually unbind it. Inactive owners return an empty handle. |
| destructor | Calls `close()` when active. An unbind failure is logged as a warning because a destructor cannot return an error. |

The object is movable and non-copyable. Moving transfers ownership and leaves
the source inactive; destroying the moved-from object does not unbind.
Move assignment unbinds the previous target allocation first. A moved-from
owner can be reused only by move-assigning a new owner to it.

## Lifetime and error rules

- **The core must outlive the `BoundMemory` and every released raw handle it
  created.** The owner stores a non-owning pointer to its core.
- Complete all CPU and GPU users before `close()` or destruction. This wrapper
  tracks allocation ownership, not outstanding kernels or pointers.
- `BoundMemory` does not add synchronization or thread safety. Do not close or
  move one object concurrently from multiple threads.
- Prefer `close()` when the caller must observe an unbind failure. The
  destructor can only make a best-effort attempt and log failure.
- Use `release()` when a legacy API expects the raw binding. Releasing
  suppresses automatic cleanup; it is not a way to check whether cleanup
  succeeded.
- `bind_owned` returns the backend's `std::error_code` unchanged. Unsupported
  bindings, invalid sizes, and allocation failures follow the same contract as
  `Core::bind`.

## Related

See [Control plane](control-plane.md) for synchronization rules and
[Implementation status](implementation-status.md) for which bindings are
available on each platform.
