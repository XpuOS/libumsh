# gpu_bandwidth_ext

这套 benchmark 整理自 Spark/GB10 上的 `gpu_bandwidth` 外部 host mapping 实验。

目标是：

> 对一块 `cudaHostAllocMapped | cudaHostAllocWriteCombined` buffer，在 UVM external mapping 阶段 force GPU PTE 为
> `cached/uncached` 和 `SYS_COH/SYS_NONCOH` 后，测 GPU read/write 带宽。

## 当前测试方法

- 每个配置都做 **exact whole-range PTE force 验证**，输出 `PTE_VERIFY`
- 二进制在计时外做两次整段 payload 验证：CPU 写/GPU 读和 GPU 写/CPU 读，
  输出 `PAYLOAD_VERIFY`
- 每次 test kernel 前先跑一次 `128MB device-memory` `L2 flush kernel`
- `flush` 不计入带宽时间
- read kernel 先在每个 256-thread block 内归约 payload checksum，再由每个
  block 对全局 sink 做一次原子累加。sink 的可观察副作用防止 payload load
  被优化掉，同时避免所有线程串行争用同一个全局原子；计时主体仍是整段
  payload read
- `iterations` / `launches_per_batch` 表示 **每个 measured batch 的 test kernel launch 数**
- `warmup_launches` 表示 **不计入统计的 launch 次数**
- `--measured_launches` 是兼容保留的 CLI 名称，实际表示
  `measured_batches`；总计时 launch 数是
  `launches_per_batch * measured_batches`

CSV 同时保留旧列 `iterations`、`measured_launches`，并显式输出
`launches_per_batch`、`measured_batches`、`total_launches`、`total_ms` 和
每次 launch 的 `avg_ms`。`bandwidth_gb_s` 使用全部 measured launch 的字节数
除以 `total_ms`。

`PAYLOAD_VERIFY` 只证明在无并发、CUDA kernel/stream 已完成的 benchmark
边界上，目标整段能够双向传递确定性 payload。kernel completion 可能带来额外的
可见性效果，因此这是一项 benchmark sanity check，不能替代 persistent-kernel
correctness test，也不能用来证明某个 cache policy 在 kernel 内正确。

## 四种 GPU 配置

- `coh cached`
- `coh uncached`
- `noncoh cached`
- `noncoh uncached`

这里的 `coh/noncoh` 是已有脚本保留的底层 aperture 标签，不是完整的
correctness 语义：

| 脚本标签 | UVM override | Spark 实测语义 |
| --- | --- | --- |
| `coh` | `SYS_COH` | two-way CC |
| `noncoh` | `SYS_NONCOH` | one-way CC |

真正的 no-CC 当前没有 UVM override 值，不能用 `SYS_NONCOH` 代替。
`cached/uncached` 是独立的 GPU PTE cacheability 轴。

## 代码结构

- [benchmark.hpp](./benchmark.hpp)
  - 常量、size/iteration 表、选项定义、kernel launcher 声明
- [kernel.cu](./kernel.cu)
  - `prime`
  - `l2_flush`
  - `read`
  - `write`
- [main.cpp](./main.cpp)
  - host 侧流程
  - pause / touch-only / csv 输出
- [run_gpu_bandwidth_matrix.sh](./run_gpu_bandwidth_matrix.sh)
  - 四配置 runner
  - exact range 验证
  - 结果汇总
- [check_kernel_module.sh](./check_kernel_module.sh)
  - 检查当前 `nvidia_uvm` 是否带 override 参数

## 内核模块要求

当前运行的 `nvidia_uvm` 必须暴露这些参数：

- `uvm_debug_external_map`
- `uvm_external_override_length`
- `uvm_external_override_page_size`
- `uvm_external_override_va_start`
- `uvm_external_override_va_size`
- `uvm_external_override_cached`
- `uvm_external_override_aperture`
- `uvm_external_override_host_start`
- `uvm_external_override_host_size`
- `uvm_external_override_host_length`

可以先跑：

```bash
./check_kernel_module.sh
```

## 运行

先编译 benchmark：

```bash
cmake --build <build_dir> --target benchmark_cuda_gpu_bandwidth_ext
```

再运行四配置矩阵：

```bash
./run_gpu_bandwidth_matrix.sh --binary <path/to/benchmark_cuda_gpu_bandwidth_ext>
```

可选：

```bash
./run_gpu_bandwidth_matrix.sh \
  --binary <path/to/benchmark_cuda_gpu_bandwidth_ext> \
  --buffer-bytes 1073741824 \
  --warmup-launches 1 \
  --measured-launches 1
```

也可以显式请求 runner 临时加载 patched UVM：

```bash
./run_gpu_bandwidth_matrix.sh \
  --reload-uvm \
  --uvm-module /path/to/patched/nvidia-uvm.ko \
  --binary <path/to/benchmark_cuda_gpu_bandwidth_ext>
```

自动 reload 会先归档原模块的 `/proc/modules` 状态、路径和 SHA-256、加载中
与文件中的 `srcversion`，以及全部导出的 module parameter。只有原模块为
`Live`、引用计数为零、加载中身份与可恢复的磁盘文件一致时才会切换；EXIT
trap 随后卸载测试模块，以捕获的参数从原路径恢复并逐项验证。如果无法证明
能够可靠恢复，脚本会拒绝 `--reload-uvm`，此时必须在脚本外完成模块部署和
恢复，再去掉该选项运行 benchmark。
