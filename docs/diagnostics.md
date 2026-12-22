# Transfer resolution and `umsh doctor`

This document covers the diagnostics feature. It helps answer two questions
on a running machine:

1. Given a binding, direction, boundary, and read/write choices, can the
   registry select **both** the writer and reader endpoints?
2. What platform, runtime coherency, effective binding, and endpoint
   capabilities did this process actually observe?

These answers describe the policy registry. They do not prove that a sender
and receiver pair forms a correctness-validated protocol. Use the
[policy-transfer tests](../examples/correctness_tests/README.md) before
treating any combination as a usable application protocol.

## Resolve a transfer pair

Include `<umsh/core/transfer_resolution.hpp>`. Fill a `TransferRequest` with the
same runtime `CapabilityQuery` and optional `ReadOptions`/`WriteOptions` you
would pass to `Core::query_read_policy` and `Core::query_write_policy`:

```cpp
#include <umsh/core/core.hpp>
#include <umsh/core/transfer_resolution.hpp>

const auto info = core->binding_info(memory);
umsh::core::TransferRequest request{
    .query = {
        .binding = info.effective,
        .backing = info.backing,
        .same_backing = info.same_backing,
        .direction = umsh::policy::Direction::CpuToGpu,
        .boundary = umsh::policy::Boundary::InterKernel,
    },
    .read = {.policy = umsh::policy::ReadPolicy::AfterInvalidate},
    .write = {.policy = umsh::policy::WritePolicy::ThenFlush},
};
const auto resolution = umsh::core::resolve_transfer(*core, request);

if (resolution.usable()) {
    // Use resolution.writer.implementation_id and
    // resolution.reader.implementation_id to implement the protocol.
} else {
    // resolution.error is an existing umsh::Error code. Inspect
    // resolution.writer and resolution.reader for full per-endpoint reasons.
}
```

`TransferResolution` always contains both `PolicyCapability` values, even when
`error` is set. `usable()` means both endpoints are selectable:

- a `Supported` endpoint may be selected with automatic implementation
  choice;
- an `Experimental` endpoint requires an explicitly selected implementation
  through either `ImplementationChoice` or an exact ID;
- an `Unsupported` endpoint fills `error` using the same mapping as
  `Core::resolve_read_policy`/`resolve_write_policy`.

The writer is resolved before the reader, so if both fail, `error` is the
writer's error. The per-endpoint capabilities remain available for display.
The resolver does not run a GPU kernel, allocate memory, or perform a
correctness test.

## `umsh doctor`

The command-line tool is built with the examples:

```bash
build-release/examples/custom/umsh_doctor/umsh_doctor
build-release/examples/custom/umsh_doctor/umsh_doctor --json
build-release/examples/custom/umsh_doctor/umsh_doctor --device 1
build-release/examples/custom/umsh_doctor/umsh_doctor --probe-size 4096
```

It uses the current compiled platform/backend. The default probe uses the
current device index `0`, the default `BindOptions`, and a 4096-byte binding.
`--device` selects another Core device index and `--probe-size` selects the
probe allocation size. The probe makes an actual `Core::bind` call and then
unbinds it, so a successful run does allocate memory; it launches no kernels.

Exit codes:

| Code | Meaning |
| --- | --- |
| `0` | `stage` is `ready`: core initialization, runtime coherency, probe binding, endpoint enumeration, and unbind succeeded |
| `1` | A Core stage returned an error; the report still prints the failing stage and any available details |
| `2` | Invalid command-line arguments |

The human-readable output starts with `backend`, `platform`, `device_index`,
`initialized`, `stage`, `error`, `runtime_coherency`, binding attributes, and
then one `capability:` line for each of the 36 endpoint rows (two directions,
three boundaries, three read policies, three write policies).

### JSON schema version 1

`--json` produces one JSON object with these fields:

| Field | Meaning |
| --- | --- |
| `schema_version` | `1` for this format |
| `backend` | `intel`, `cuda`, `rocm`, or `unknown` |
| `platform` | compile-time target, e.g. `RAPTOR`, `ORIN`, `SPARK`, or `UNKNOWN` |
| `device_index` | requested Core device index |
| `initialized` | whether Core initialization returned success |
| `stage` | `ready`, or the first failed stage: `create_core`, `initialize`, `runtime_coherency`, `bind`, `unbind` |
| `error` | `""` on success, otherwise the Core error message |
| `runtime_coherency` | resolved string or `null` before it is known |
| `binding` | effective and requested `BindOptions`, backing kind, verification level, `same_backing`, or `null` if no successful bind |
| `capabilities` | array of endpoint rows, each with `role`, `direction`, `boundary`, `policy`, `support`, `cause`, `implementation_id`, and `detail` |

`capabilities` is empty when initialization or binding failed. A capability row
with `support: "Supported"` still means only that the individual endpoint is
registered under the queried attributes. `Experimental` implementations need
explicit selection in an application; `Unsupported` rows include a cause.

## Library API

`<umsh/diagnostics/doctor.hpp>` exposes:

- `DoctorOptions{device_index, probe_size, requested}`
- `run_doctor(options)` → `DoctorReport`
- `format_doctor_text(report)` and `format_doctor_json(report)`

`DoctorReport` contains the same fields as the JSON object. It also exposes
`ready()`, which is true only when `stage == "ready"`. Errors are reported in
the returned value rather than thrown for failed Core calls. Process-level
aborts or failures inside a backend/driver are outside what a return-value
diagnostic can capture; run the tool on a supported, healthy platform/runtime.

The reporter copies `BindingInfo` and capability records from the live Core,
so callers can format or compare a report after the probe memory has been
released. `run_doctor` leaves no binding allocated after a successful run; if
its `unbind` stage fails, `stage` is `unbind` and the report is not ready.
