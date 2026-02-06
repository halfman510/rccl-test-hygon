# mccl-test

MCCL 基准与正确性测试小工具集，支持多数据类型、多 size sweep、多算子。

## 快速开始

编译单个算子：

```
cd test
./mcc.sh
```

按提示输入算子文件名（例如 `allreduce.mu`），会生成 `allreduce_perf`。

编译全部算子：

```
cd test
./mcc.sh --all
```

运行单个可执行文件：

```
cd test
./run.sh
```

运行全部可执行文件（输出汇总到 `allop.log`）：

```
cd test
./run.sh --all
```

## 参数说明

通用参数（所有算子一致）：

- `-b, --minbytes <bytes>`：size sweep 起始字节数。
- `-e, --maxbytes <bytes>`：size sweep 结束字节数。
- `-f, --stepfactor <factor>`：size 递增倍数（默认 2）。
- `-i, --stepbytes <bytes>`：size 固定步长（优先于 stepfactor）。
- `-n, --iters <iters>`：计时迭代次数。
- `-w, --warmup_iters <iters>`：预热次数。
- `-m, --agg_iters <iters>`：每次计时聚合的 collective 次数。
- `-c, --check <0|1>`：是否校验（默认 1）。
- `--check-samples <K>`：校验采样点数。
- `-z, --blocking [0|1]`：是否阻塞同步。
- `--inplace` / `--noinplace`：是否启用 in-place（算子需支持）。
- `-r, --root <rank>`：root rank（适用于带 root 的算子）。
- `-d, --datatype <name>`：数据类型（float32/float16/bf16/int32/int8）。
- `--all-dtypes`：遍历全部支持的数据类型。

常用 size 范围：

- 1 KB ～ 1 MB：`-b 1024 -e 1048576`
- 1 MB ～ 1 GB：`-b 1048576 -e 1073741824`

## 典型用法

单算子、多 dtype、多 size：

```
./run.sh
```

运行参数示例（按提示输入）：

```
--all-dtypes -b 1024 -e 1048576 -f 2 -w 5 -n 20 -m 1 -c 1 --check-samples 8 --inplace
```

全算子、多 dtype、多 size（输出到 `allop.log`）：

```
./run.sh --all --all-dtypes -b 1024 -e 1048576 -f 2 -w 5 -n 20 -m 1 -c 1 --check-samples 8 --inplace
```

## 日志

- 单算子运行：默认输出到 `${算子名}.log`，可通过 `--log <file>` 指定。
- 全部运行：输出统一写入 `allop.log`。

## 当前算子列表

- allreduce
- allgather
- reduce
- broadcast
- reducescatter
- sendrecv

## 不支持算子列表
- alltoall
- gather
- scatter
