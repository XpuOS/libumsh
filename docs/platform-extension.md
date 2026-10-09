# Extending libumsh to another platform

Start with the [Intel](intel.md) or [NVIDIA](nvidia.md) setup guide for the
closest backend. Build natively on the target and keep its build directory
separate from other devices. A known backend may expose low-level operations
without providing a complete default transfer plan.

## Device identity and capabilities

[DetectCPUAndGPU.cmake](../cmake/DetectCPUAndGPU.cmake) selects the native
backend and compile definitions. Existing target values are `AUTO`,
`RAPTOR`, `ARROW`, `LUNAR`, `METEOR`, `ORIN`, and `SPARK`.
An unrecognized platform must remain unknown until its implementation is
defined; selecting another product's name is not a compatibility mechanism.

Bring up one runtime binding with
`build-release/examples/custom/policy_probe/umsh_policy_probe`. Inspect the
actual backing, effective attributes, `same_backing`, and verification method.
A successful copy after kernel completion does not prove visibility inside a
running kernel.

Support depends on direction, boundary, page type, CPU/GPU cacheability,
coherency, and cooperation scope. Keep unavailable combinations explicit.
Do not alias unsupported binding or policy choices to a convenient fallback.

## Source changes

| Component | Location | Responsibility |
| --- | --- | --- |
| Native detection | [cmake/DetectCPUAndGPU.cmake](../cmake/DetectCPUAndGPU.cmake) | Identify the architecture and select one backend. |
| Backend selection | [include/umsh/core/backend_select.hpp](../include/umsh/core/backend_select.hpp) | Connect compile definitions to the concrete Core. |
| Binding and policy capabilities | [include/umsh/core/backends/](../include/umsh/core/backends/) | Allocate/import memory, report effective attributes, register implemented operations. |
| Policy contracts | [include/umsh/policy.hpp](../include/umsh/policy.hpp) | Describe operation semantics, scope, support level, and implementation identity. |
| Default plans | [include/umsh/default_config.hpp](../include/umsh/default_config.hpp) | Specialize platform plans only for supported binding and operation combinations. |
| Control words | [include/umsh/control/](../include/umsh/control/) | Implement cross-device ordering, atomicity, and control-memory lifetime. |

For a new platform, add its native detector and accepted target name, then
implement and register its binding and policy mechanisms. Specialize
`PlatformDefault` with a `StaticTransferPlan` where the complete contract is
available. Mark extension defaults with the appropriate provenance; do not
reuse another platform's reference profile or mislabel an extension as a
paper-derived default.

## Validation

Add positive and negative default-selection cases under [tests/](../tests/).
Keep unsupported selections rejected at compile time where the API requires it.
For Intel device code, rebuild the generated OpenCL header from
`include/umsh/core/backends/intel/gpu.cl.in`; do not edit generated copies.

On the device, first establish binding/import and independent control
progress, then exercise the [policy-transfer matrix](../examples/correctness_tests/README.md).
Use several fresh processes, seeds, and sizes. A timeout or unsupported
control path is inconclusive, not evidence of a data-policy failure.
Instruction-sensitive implementations also need inspection of the final device
ISA or relevant driver mapping behavior.

Run the public [control-operation tests](control-plane.md#run-the-control-operation-tests)
for any newly registered control backend. In particular, verify system-wide
atomicity and ordering before enabling ownership/lock primitives.

Once correctness is established, use the [benchmarks](benchmarks.md) to measure
the implementation. Select page pools, supported instruction/cooperation
scopes, and storage paths for the new system; performance availability does
not automatically follow from a working binding.
