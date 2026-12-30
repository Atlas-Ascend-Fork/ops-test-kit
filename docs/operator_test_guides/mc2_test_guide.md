# MC2 算子测试指南

## 使用须知

`ttk mc2` 测试通信计算融合（MC2）算子：从 CSV 或 XLSX 表读取用例，为每个 rank 起一个进程建通信域，跑融合算子并与参考结果比对。

与其它通路的区别：

- **用例表支持 CSV 和 XLSX**（列名见 [用例表字段](#三用例表字段)）
- **一次测试涉及多个 rank**，需要多卡和通信域
- **精度分两趟**：先跑 CPU 真值，再跑设备侧比对

算子实现不在本仓，而在算子仓 `mc2/<op>/tests/assets/impl/operators/` 下，通过环境变量 `TTK_MC2_OP_REPO` 定位。

文档导览：

1. **[环境准备](#一环境准备)**
2. **[精度测试](#二精度测试)**
3. **[用例表字段](#三用例表字段)**
4. **[场景说明](#四场景说明)**
5. **[结果与产物](#五结果与产物)**
6. **[常用场景示例](#六常用场景示例)**
7. **[常见问题](#七常见问题)**

## 一、环境准备

### 1. 基本环境

- Python 3.8+
- 完成 CANN 包安装并 source 环境变量

```shell
source /usr/local/Ascend/cann/set_env.sh
```

算子实现另外依赖 `torch`、`torch_npu`、`en_dtypes`、`ml_dtypes`、`openpyxl`、`pandas`、`psutil`。
自检：

```shell
python -c "
for m in ['torch','torch_npu','en_dtypes','ml_dtypes','openpyxl','pandas','psutil']:
    try: __import__(m); print('OK ', m)
    except Exception: print('缺失', m)
"
```

### 2. 算子仓

算子类的实现位于算子仓（如 `ops-transformer`）：

```text
ops-transformer/mc2/<算子>/tests/assets/impl/operators/<算子类>.py
```

TTK 扫描各算子的 `tests/assets/impl/operators/*.py`，按用例表的 `op_name` 查找 `@class_registry` 注册的类。沿用现有场景接入新算子时，只需在算子仓提供适配器和用例，无需修改 TTK 的映射表。

- 各算子的模块文件名和注册名应分别保持唯一。以下划线开头或不符合 Python 标识符规则的模块名会被跳过。
- 算子类可从 `mc2.<算子>.tests.assets.impl` 导入参考计算和输入生成函数。多算子共享的实现放在算子仓的 `mc2/common/tests/assets`。

显式设置 `TTK_MC2_OP_REPO` 后，TTK 只加载指定目录。若该目录缺少 `mc2`，执行将报错。未指定时，TTK 从检出目录逐级向上查找同级的 `ops-transformer`。

建议两个仓放在同一父目录，可省略环境变量：

```text
~/
├── ops-test-kit/
└── ops-transformer/
```

### 3. 环境变量

```shell
export PYTHONPATH=<ttk 检出目录>:$PYTHONPATH   # 未 pip 安装 ttk 时必需
export TTK_MC2_OP_REPO=<算子仓根目录>          # 两个仓不同父目录时必需
```

> [!TIP]
> `ASCEND_LAUNCH_BLOCKING` 由框架在起 rank 进程前自动设为 `1`，用于串行化集合通信、避免多卡死锁，无需手工设置。
> 跑性能用例时需显式设为 `0` 以避免采集失真。

### 4. 自检

`--dry-run` 只解析用例表并打印分派结果，不执行：

```shell
python -m ttk mc2 -i <用例表> --sheet test --ti 0 \
    --scene one_hccl_cpu --world-size 2 --dry-run
```

输出示例：

```text
--ti       : [0]
world_size : 2
devices    : rank -> [0, 1]
cases      : 1
  [1] <用例名>  op=<算子名>  bin=<...>
```

## 二、精度测试

### 1. 两趟执行，顺序不可颠倒

第一趟生成 CPU 参考数据，第二趟执行设备侧算子并比对。基础算子可对比融合算子输出、HCCL 小算子级联结果和 CPU 真值。具体判据由算子适配器实现。

当前 rank 进程在进入场景前会绑定 NPU。即使第一趟只在 CPU 上计算，也要分配对应数量的设备。

| 趟次 | scene | 作用 | 是否占卡 |
|------|-------|------|---------|
| 第一趟 | `one_hccl_cpu` | 用 CPU 和 Gloo 准备参考数据 | 是 |
| 第二趟 | `one_hccl_graph` 或 `one_hccl_npu` | 执行图或单算子场景并比对 | 是 |

> [!IMPORTANT]
> 两趟之间**不能删除** `bin_path/`，否则第二趟因找不到真值而全部判 FAIL。
> 两趟应在**同一个工作目录**执行，产物路径相对当前目录。

### 2. 基础命令

```shell
# 第一趟：CPU 真值
python -m ttk mc2 -i <用例表> --sheet test --ti 0-99 \
    --scene one_hccl_cpu --world-size 2

# 第二趟：图通路比对
python -m ttk mc2 -i <用例表> --sheet test --ti 0-99 \
    --scene one_hccl_graph --world-size 2
```

走单算子模式（不入图）时，第二趟改用 `--scene one_hccl_npu`。

默认使用 `shared`，每趟内的多行用例共用一组 rank 进程。若用例需要独立的通信窗口或图执行状态，两趟命令均加上 `--case-isolation process`。手工运行时按场景和隔离方式分组选行，同组两趟使用相同的 `--ti` 和 `--world-size`。

### 3. 选用例：`--ti`

`--ti` 为 **0-based** 的用例序号，与其它通路一致：

| 写法 | 含义 |
|------|------|
| `--ti 5` | 第 6 条 |
| `--ti 0-99` | 序号 0~99，共 100 条 |
| `--ti 0,2,6` | 第 1、3、7 条 |
| `--ti 0-2,7,10-11` | 范围与跳选混合 |

序号超出表内行数时跳过并告警，可放心写 `--ti 0-9999`。

查用例表行数：

```shell
python -c "
from openpyxl import load_workbook
wb = load_workbook('<用例表>', read_only=True, data_only=True)
print('rows:', wb['test'].max_row - 1)
"
```

查某算子占用哪些序号：

```shell
python -c "
from openpyxl import load_workbook
wb = load_workbook('<用例表>', read_only=True, data_only=True)
rows = list(wb['test'].iter_rows(values_only=True))
t = [str(x).strip() for x in rows[0]]
i = t.index('op_name')
cur = None
for n, r in enumerate(rows[1:]):
    if r[i] != cur:
        cur = r[i]; print(f'{n:5d}  {cur}')
"
```

### 4. 指定物理卡

`--devices` 指定 rank 0..N-1 使用的物理卡，缺省用 `0..world_size-1`：

```shell
--devices 2,3        # rank0->卡2, rank1->卡3
--devices 0-3        # rank0..3 -> 卡0..3
--devices 0-7,^3     # 卡0~7 但排除卡3
```

### 5. 参数一览

| 参数 | 说明 |
|------|------|
| `-i` / `--input` | 用例表路径，必填。基础表可保存在算子仓的 `tests/st/<arch>/` |
| `--sheet` | 用例表的页名，可省略（缺省首个工作表；csv 无页名） |
| `--ti` | 0-based 用例序号，必填 |
| `--scene` | 场景名，见[场景说明](#四场景说明) |
| `--world-size` | 通信域 rank 数，`one_hccl*` 场景必填 |
| `--plat` / `--platform` | SoC 版本，与其它通路同一写法，如 `--plat=Ascend950PR_9589`；缺省由主机自动探测 |
| `--devices` | 物理卡编号表达式 |
| `--case-isolation` | 默认 `shared`，同批用例复用进程和通信域。`process` 为每条用例重建进程和通信域，适合窗口大小或通信资源不能复用的场景。图模式下隔离用例使用 `spawn`，共享批次沿用 `fork` |
| `--ep` / `--tp` | EP / TP 域大小，双通信域用例使用 |
| `--comm-mode` | 通信引擎选择：`ccu` / `ai_cpu` / `None`；不填则取用例表的 `comm_mode` 列 |
| `--weight-same` | 置 1 时各 device 使用相同权重，allgather 用例额外校验 md5 |
| `--master-ip` / `--master-port` | 多机场景的主节点地址 |
| `--server-num` / `--server-index` / `--dev-num` | 多机场景的节点划分 |
| `--recheck-num` / `--recheck-base-seed` / `--recheck-level` | 精度复检轮数与种子 |
| `--dry-run` | 只解析用例表并打印分派结果 |

## 三、用例表字段

用例表为 csv 或 xlsx，首行为列名；xlsx 可用 `--sheet` 指定页名，缺省首个工作表。核心字段：

| 字段 | 是否必填 | 说明 |
|------|---------|------|
| `op_name` | **是** | 算子名，需与注册名一致，如 `aclnnQuantAllReduce` |
| `case_name` | **是** | 用例名，用于结果标识与产物目录名 |
| `input_tensor_shape` | 由算子决定 | 输入张量 shape 列表，如 `[[4096,1536],[1536,12288]]` |
| `input_tensor_dtype` | 由算子决定 | 输入 dtype 列表，如 `['bf16','bf16']` |
| `input_tensor_range` | 由算子决定 | 输入数值范围，如 `[(-5.0,5.0),(-3.0,3.0)]` |
| `world_size` | 由表格决定 | 含 `ttk_scene` 的用例必须填写，且与 `--world-size` 一致 |
| `ttk_scene` | 否 | 算子仓 CI 按设备场景分组，手工执行时通过 `--scene` 选择相应场景 |
| `case_isolation` | 否 | 算子仓 CI 按隔离方式分组，手工执行时通过 `--case-isolation` 选择 |
| `graph_type` | 否 | `0` 不入图 / `1` 静态图 / `2` 动态图，缺省 `0` |
| `seed` | 否 | 数据生成种子，缺省 `1` |
| `output_dtype` | 否 | 输出 dtype |
| `is_bias` / `is_trans_b` | 否 | 是否带 bias / 是否转置权重 |
| `reduce_op` | 否 | 规约算子：`sum` / `max` / `min`，缺省 `sum` |
| `comm_mode` | 否 | 通信引擎选择：`ccu` / `ai_cpu` / `None`；整批须一致，见[通信引擎](#soc-与通信引擎) |

其余列（各类量化参数、格式、标志位等）由算子实现自行读取，框架不解释。

> [!NOTE]
> 表格单元格按 Python 字面量解析；非字面量的文本（如 dtype 名称）按原字符串保留。
> `reduce_op` 列会映射为 Python 内建的 `sum`/`max`/`min` 函数对象，因为算子侧按函数对象比较。

### graph_type 的实际效果

| 值 | 执行形态 |
|----|---------|
| `0` | 不编译，等价单算子模式 |
| `1` | `torchair.get_npu_backend()` + `torch.compile(dynamic=False)`，静态 shape |
| `2` | `torchair.get_npu_backend()` + `torch.compile(dynamic=True)`，动态 shape |

以上规则适用于按 `graph_type` 分派的算子。使用独立图编译入口的算子以适配类的 `get_graph` 为准。

## 四、场景说明

### 多卡场景（需 `--world-size`）

| scene | 用途 | 占卡 |
|-------|------|------|
| `one_hccl_cpu` | 生成 CPU 真值，rank 进程会绑定 NPU | 是 |
| `one_hccl_graph` | 图通路精度比对 | 是 |
| `one_hccl_npu` | 单算子通路精度比对 | 是 |
| `one_hccl` | 性能采集 | 是 |
| `one_hccl_dfx` | DFX 日志收集 | 是 |
| `one_hccl_npu_baseline` / `one_hccl_graph_baseline` | 与已存基线比对 | 是 |
| `one_hccl_aclnn_golden` | 保存级联输出供 aclnn 通路使用 | 是 |
| `recheck_save` / `recheck_graph` | 多轮不同种子的精度复检 | 是 |

### 单卡场景

| scene | 用途 |
|-------|------|
| `cpu` | 单卡 CPU 真值 |
| `npu` / `graph` | 单卡单算子 / 图通路 |
| `aclnn` / `aclnn_golden` | aclnn 通路 |
| `performance` | 单卡性能 |
| `determin` / `determin_graph` | 确定性（两次运行比对 md5） |
| `dfx` / `dfx_graph` | 单卡 DFX |

场景注册表位于 `ttk/core_modules/mc2/scenes.py` 的 `SCENES`。

### SoC 与通信引擎

`--plat` 与其它通路同名同义，取 CANN 的 SoC 版本名（如 `Ascend950PR_9589`）。
框架据此推出算子代码使用的短标签，再按短标签选择默认通信引擎，一般无需干预：

一次运行只建一个 HCCL 通信域，引擎只有一个人选，按下面的顺序确定：

1. 命令行 `--comm-mode` 有值 → 用它，并覆盖表里每行的 `comm_mode`；
2. 否则用表里的 `comm_mode` 列（`ccu` / `aiv_urma` → 6，`ai_cpu` / `aicpu` → 2，
   空 / `None` 视为未指定，走平台默认值）；
3. 选中的用例里若出现多个不同的 `comm_mode`，直接报错，提示拆表或用 `--comm-mode`
   固定一个引擎——避免像参考实现那样只取首行、把其余行带到错的通信域上。

| 平台 | `--plat` 取值示例 | 框架标签 | 默认 `comm_engine` |
|------|------------------|---------|-------------------|
| A2 | `Ascend910B2` | `910B` | 0 |
| A3 | `Ascend910_9362` | `910C` | 0 |
| A5 | `Ascend950PR_9589` | `910D` | 2 |

短标签（`910B` / `910C` / `910D` / `310P`）也可以直接传给 `--plat`，便于沿用旧脚本。

> [!WARNING]
> 910D 上若 `comm_engine` 为 0，融合算子会静默挂死而非报错。
> 框架已按 SoC 自动取值，不要手工覆盖。

确认探测结果：

```shell
python -c "
import ctypes
r = ctypes.CDLL('libruntime.so'); b = ctypes.create_string_buffer(b'\xff'*256, 256)
r.rtGetSocVersion(b, ctypes.c_uint32(256)); print(b.value.decode())
"
```

## 五、结果与产物

### 1. 判定结果

每个算子一份 `<op_name>_result.csv`，位于当前工作目录：

```csv
用例名,rank,判定
redline_x2d_case_1,0,"('PASS', 100.0)"
redline_x2d_case_1,1,"('PASS', 100.0)"
```

格式为 `用例名, rank, 判定`。请核对本次调用的所有用例和各 rank 的第三列。进程异常、用例抛出异常或精度接口明确返回失败时，命令会返回非零退出码。部分适配类只写 CSV，退出码为零也需要检查结果是否完整。运行前应隔离结果目录，避免混入历史结果。

汇总：

```shell
for f in *_result.csv; do
  printf '%-42s PASS=%-5s FAIL=%s\n' "${f%_result.csv}" \
      "$(grep -c PASS "$f")" "$(grep -c FAIL "$f" || true)"
done
```

### 2. 产物目录

均相对当前工作目录：

```text
<工作目录>/
├── bin_path/<op_name>/<case_name>/
│   ├── input/<rank>/            输入数据
│   └── output/<rank>/           真值与输出（output_cpu.bin 等）
├── <op_name>_result.csv         精度判定
├── <op_name>_performance_result.csv   性能结果（仅性能场景）
└── Profiling_Result_*/          性能原始采集（仅性能场景）
```

> [!TIP]
> CPU 真值为裸 bin，大 shape 用例单条可达数百 GB。
> 建议按算子或按批执行，每批跑完清理 `bin_path/`，`*_result.csv` 保留。

### 3. 覆盖率核对

仅统计 PASS 数不足以说明覆盖完整，遗漏的用例不会报错。跑完核对：

```shell
python - <<'PY'
import csv, glob, os, collections
from openpyxl import load_workbook

wb = load_workbook('<用例表>', read_only=True, data_only=True)
rows = list(wb['test'].iter_rows(values_only=True))
t = [str(x).strip() for x in rows[0]]
i_op, i_name = t.index('op_name'), t.index('case_name')
exp = collections.defaultdict(set)
for r in rows[1:]:
    exp[r[i_op]].add(r[i_name])
wb.close()

got = collections.defaultdict(set)
for p in glob.glob('*_result.csv'):
    with open(p) as fh:
        for rec in csv.reader(fh):
            if rec:
                got[os.path.basename(p)[:-len('_result.csv')]].add(rec[0])

missing = False
for op in sorted(exp):
    n = len(exp[op] - got.get(op, set()))
    if n:
        missing = True
        print(f'{op}: 缺 {n} 条')
print('全部覆盖' if not missing else '有遗漏')
PY
```

## 六、常用场景示例

### 1. 单算子冒烟

先确认环境与用例表可用，只跑某算子的前两条：

```shell
python -m ttk mc2 -i <用例表> --sheet test --ti 0-1 \
    --scene one_hccl_cpu --world-size 2
python -m ttk mc2 -i <用例表> --sheet test --ti 0-1 \
    --scene one_hccl_graph --world-size 2
```

### 2. 分批跑全量

大用例表按批执行，每批跑完清理产物：

```shell
for s in $(seq 0 10 848); do
  e=$((s+9)); [ $e -gt 848 ] && e=848
  python -u -m ttk mc2 -i <用例表> --sheet test --ti "$s-$e" \
      --scene one_hccl_cpu --world-size 2
  sleep 20                                   # 等 HCCL 端口释放
  python -u -m ttk mc2 -i <用例表> --sheet test --ti "$s-$e" \
      --scene one_hccl_graph --world-size 2
  rm -rf bin_path/*
done
```

> [!NOTE]
> 两趟之间建议留 20 秒以上。HCCL 默认监听 16666 端口，间隔过短会报
> `Communication_Error_Bind_IP_Port(EI0020)`。

### 3. 指定物理卡

避免与其他人抢占同一张卡：

```shell
python -m ttk mc2 -i <用例表> --sheet test --ti 0-9 \
    --scene one_hccl_graph --world-size 2 --devices 2,3
```

### 4. 性能采集

性能场景需关闭同步执行，避免采集失真：

```shell
export ASCEND_LAUNCH_BLOCKING=0
python -m ttk mc2 -i <用例表> --sheet test --ti 0-9 \
    --scene one_hccl --world-size 2
```

结果写入 `<op_name>_performance_result.csv`，包含 `mc2_prof`（融合算子耗时）、
`golden_prof`（级联参考耗时）、`prof_rate`（加速比）、`mask_rate`（掩盖率）等列。

### 5. 多机运行

跨节点时指定主节点与节点划分：

```shell
python -m ttk mc2 -i <用例表> --sheet test --ti 0-9 \
    --scene one_hccl_graph --world-size 16 \
    --master-ip <主节点IP> --master-port 50001 \
    --server-num 2 --server-index 0 --dev-num 8
```

两个节点分别以不同 `--server-index` 执行。

## 七、常见问题

### 启动类

| 现象 | 原因与处理 |
|------|-----------|
| `No module named 'ttk'` | 未设 `PYTHONPATH`，见[环境变量](#3-环境变量) |
| `No module named 'torch_npu'` | Python 环境不对，确认已激活装有依赖的环境 |
| `operator repo not found` | 未设 `TTK_MC2_OP_REPO`，且两仓不在同一父目录 |
| `no operator class named 'xxx'` | 核对 `op_name` 与注册名，并检查 `op_class.* unavailable` 日志中的缺失依赖 |
| `case table not found` | `-i` 指定的路径错误 |
| `Sheet 'xxx' not found in ...` | `--sheet` 页名错误，报错信息会列出可用页名 |

### 运行类

| 现象 | 原因与处理 |
|------|-----------|
| 第二趟全 FAIL | 第一趟未执行，或 `bin_path/` 被删除；确认 `bin_path/<op>/<case>/output/0/output_cpu.bin` 存在 |
| 第二趟部分 FAIL | 对应用例的第一趟未能产出真值，单独重跑该序号的 `one_hccl_cpu` |
| `Communication_Error_Bind_IP_Port(EI0020)` | HCCL 端口被占用，两趟之间留 20 秒以上，或等待他人任务结束 |
| `AICPU execution is abnormal`（507018 / code 15） | 设备侧瞬时故障，重新执行该用例通常即可恢复 |
| 多卡场景死锁 | 确认未把 `ASCEND_LAUNCH_BLOCKING` 显式设为 0 |
| 910D 上挂死无报错 | `comm_engine` 取值异常，确认未手工覆盖 SoC 默认值 |

### 已知限制

以下问题在实测中都会遇到，均有规避手段。

- **进程退出可能延迟**：单次执行数百条用例后，进程可能在退出阶段停留较长时间（通信资源释放），
  表现为日志不再增长但进程仍在。精度结果不受影响。建议分批执行；若批量调度，需给单批留足超时余量。

- **通信域端口复用**：HCCL 默认监听 16666 端口。同一个工作目录内两趟之间、或连续两次执行之间
  间隔过短，会报 `Communication_Error_Bind_IP_Port(EI0020)`。两次执行之间至少间隔 20 秒。

- **设备侧瞬时故障**：偶发 `AICPU execution is abnormal`（`507018`，或 `HcclAlltoAllV` 返回 `code 15`），
  与精度无关。重新执行同一用例即可通过；批量执行时建议对 FAIL 项单独重跑后再判定。

- **输出被缓冲**：日志重定向到文件时，Python 标准输出默认带缓冲，看不到实时进度。
  用 `python -u` 关闭缓冲，避免把正在计算的大 shape 用例误判为卡死。

- **大 shape 磁盘占用**：CPU 真值为裸 bin，单条用例可达数百 GB，执行前需预估剩余空间。
  建议按算子或按批执行，每批跑完清理 `bin_path/`。

## 附：代码位置

| 模块 | 职责 |
|------|------|
| `ttk/cli/mc2.py` | 命令行入口与参数 |
| `ttk/core_modules/mc2/instance.py` | 用例表加载与场景分派 |
| `ttk/core_modules/mc2/runner.py` | 每 rank 一进程、设备映射 |
| `ttk/core_modules/mc2/scenes.py` | 场景注册表 |
| `ttk/core_modules/mc2/ops.py` | 场景到算子钩子的调用编排 |
| `ttk/core_modules/mc2/opclass.py` | 算子类定位与加载 |
| `ttk/core_modules/mc2/xlsx_case.py` | 用例表解析 |
| `ttk/core_modules/mc2/devices.py` | rank 到 device 的映射 |
| `ttk/core_modules/mc2/reffunc/` | 公共能力（数据生成、比对判据、HCCL 辅助） |

框架层不含算子名与 golden 算法。新增算子时，在算子仓对应目录放置算子类即可，框架自动发现。
