# GEIR 算子测试指南

## 使用须知

`ttk geir` 把算子组装为 GE 计算图后整体编译执行，覆盖 GE 图构建、图编译、算子调度等引擎层通路。用例 CSV 字段与 Kernel 相同、另加 `dyn_input_shapes` 列，写法见 [GEIR 用例编写](./geir_case_writing_guide.md)；图融合Pass 见 [常用场景示例](#六常用场景示例)。

> [!TIP]
> GEIR 复用 Kernel 的 CSV 用例与 TestSpec 插件（注册名同 `op_name`），无需单独编写；需精确控制图编译动态维度时，追加 `dyn_input_shapes` 列。

文档导览：

1. **[环境准备](#一环境准备)**
2. **[精度测试](#二精度测试)**
3. **[性能测试](#三性能测试)**
4. **[多卡并行](#四多卡并行)**
5. **[调试](#五调试)**
6. **[常用场景示例](#六常用场景示例)**

## 一、环境准备

### 1. 基本环境

- Python 3.8+，安装 PyTorch（Golden 计算使用）
- 完成 CANN 包安装并 source 环境变量
- 依赖系统工具链 `g++`（GE 图编译）

```shell
# 默认路径安装，以root用户为例（非root用户，将/usr/local替换为${HOME}）
source /usr/local/Ascend/cann/set_env.sh
# 指定路径安装
# source ${install_path}/cann/set_env.sh
```

g++ 缺失时安装（二选一）：

```shell
yum install gcc-c++
apt install g++
```

### 2. 自定义算子包（可选）

测试自定义算子时先完成编译部署，.run 包名为 `cann-ops-xxx-custom_linux-${arch}.run`（如 `cann-ops-math-custom_linux-x86_64.run`）：

**默认路径安装**（需先 source 上述 CANN 环境变量，安装到 `${ASCEND_OPP_PATH}/vendors/` 下）

```shell
bash cann-ops-xxx-custom_linux-${arch}.run
```

**指定路径安装**（安装到 `${install_path}/vendors/${vendor_name}/` 下）

```shell
bash cann-ops-xxx-custom_linux-${arch}.run --install-path=${install_path}
source ${install_path}/vendors/${vendor_name}/bin/set_env.bash    # 使算子包生效
```

> [!TIP]
> 未安装直接使用解压目录时，手动执行：

```shell
export ASCEND_CUSTOM_OPP_PATH="${算子包路径}"
```

### 3. 安装 TTK 并检查

```shell
git clone https://gitcode.com/cann/ops-test-kit.git
cd ops-test-kit
pip install -r requirements.txt

# 检查设备信息
python3 -m ttk info
```

确认设备信息正常后再执行测试。

## 二、精度测试

```shell
# 基本执行（默认静态 shape 编译）
python3 -m ttk geir -i add.csv

# 指定设备
python3 -m ttk geir -i add.csv --devices=0

# 输出结果
python3 -m ttk geir -i add.csv -o results.csv
```

执行流程：

```
读取CSV → 生成输入数据 → 生成 Golden（CPU）→ 构建 GE 图并图编译（含 tiling）→ NPU 执行图 → 精度比对 → 输出结果
```

精度比对方法详见[精度比对方法](../reference/precision_comparison.md)。

### 1. 编译控制参数

| 参数 | 缩写 | 说明 | 默认值 |
|------|------|------|--------|
| `--const` | `-c` | 静态 shape 编译 | **开启** |
| `--dynamic` | `-d` | 动态 shape 编译；`dyn_input_shapes` 仅在本模式生效 | 关闭 |
| `--binary` | `-b` | 二进制模式：复用预编译的发布内核 | 关闭 |
| `--geir-run-mode` | | GE 图运行模式（`ge.graphRunMode`）：`train`=训练图、`inference`=推理图；推理图下 `Const` 不折叠为 `Constant`，依赖 Const 输入的融合 pass（如 depthwise 反向）才会匹配，详见[图融合Pass](../reference/geir_graph_mode.md#七图运行模式) | `train` |
| `--xpu-perf` | | 采集 XPU 远程性能（需远端 XPU 配置） | 关闭 |
| `--rerun` | | 重跑失败项（可用列：`dyn_perf_us`/`cst_perf_us`/`precision_status`）；带轮数语法如 `--rerun=precision_status:10` 见[任务执行](../task_execution_guide.md) | 无 |

> [!IMPORTANT]
> GEIR 默认开启静态编译（`-c`），与 Kernel 默认开启动态编译（`-d`）相反。`dyn_input_shapes` 仅在 `-d` 下生效，需显式指定。

```shell
python3 -m ttk geir -i add.csv            # 静态 shape 编译（默认）
python3 -m ttk geir -i add.csv -d         # 动态 shape 编译（需显式开启）
python3 -m ttk geir -i add.csv -c -d      # 静态 + 动态同时启用
python3 -m ttk geir -i add.csv -c=false -d    # 关闭静态，仅动态
python3 -m ttk geir -i add.csv -b         # 二进制模式（复用发布内核）
```

## 三、性能测试

GEIR 模式默认采集 Profiling 性能数据：

```shell
python3 -m ttk geir -i add.csv       # 默认执行（图执行 3 轮，首轮不进性能窗口）
python3 -m ttk geir -i add.csv --run=5   # 图执行轮数
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--run` | 图执行轮数：`> 1` 时首轮（冷启动）不进性能窗口，其余轮 Task Duration 取 median；`1` 采单次冷启动；`--dl 1` 时兼做轮间 MD5 一致性检查 | 3 |
| `--task-prof` | 任务级 Profiling 开关 | 开启 |

## 四、多卡并行

```shell
python3 -m ttk geir -i add.csv               # 使用全部可用 NPU 卡
python3 -m ttk geir -i add.csv --dev=2       # 使用 2 张卡
python3 -m ttk geir -i add.csv --pc=2        # 每张卡 2 个进程
python3 -m ttk geir -i add.csv --devices=0,1 # 指定使用卡 0 和卡 1
```

## 五、调试

```shell
python3 -m ttk geir -i add.csv -t add_01        # 单用例（独立日志目录自动生成）
python3 -m ttk geir -i add.csv --seed 42        # 固定随机种子（可复现）
python3 -m ttk geir -i add.csv --validate       # 仅校验 CSV 用例格式（不依赖设备）
```

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `-t` | 指定用例名（逗号分隔），只跑选定用例 | 无 |
| `--seed` | 固定随机种子，同一 CSV 连跑两次输入/Golden 逐位一致 | 随机 |
| `--validate` | 仅校验用例格式，不执行编译、输入生成、Golden 等流程 | 关闭 |
| `--dump` | Dump 数据：`full`/`in`/`out`/`golden`/`xpu` 可逗号组合，详见 [Dump 数据调试](../dump_debug_guide.md) | 关闭 |
| `--rerun` | 重跑失败项，值语法 `COLUMNS[:N]`（`N` 为复检轮数） | 无 |

## 六、常用场景示例

```shell
# 用 Kernel 的 CSV 跑 GEIR 图模式
python3 -m ttk geir -i examples/case_store/kernel/cases.csv -t add_fp16_broadcast

# 动态 shape 编译
python3 -m ttk geir -i examples/case_store/kernel/cases.csv -t matmul_v3_optional_inputs -d

# 使用自定义 Golden 插件（与 Kernel 共用同一份插件）
python3 -m ttk geir -i add.csv --plugin /path/to/my_golden.py

# GEIR 通路示例用例（dyn_input_shapes + 历史缺陷回归）
python3 -m ttk geir -i examples/case_store/geir/cases.csv --plugin examples/case_store/geir/golden.py -c -d

# 重跑精度失败的用例
python3 -m ttk geir -i add.csv --rerun=precision_status
```

> [!NOTE]
> 通用参数（用例筛选/设备并行/精度控制/调试/结果输出）见[任务执行](../task_execution_guide.md)

### 图融合Pass

`graph_ops` 列非空即图模式：用例声明**多算子 DAG**，`ttk geir` 将其组装为 GE 计算图整体编译执行，使融合 pass 的源模式在编译期真实出现，用于验证融合触发与数值等价；同一 CSV 可与单算子用例混放。

```shell
# 校验（不依赖设备）
python3 -m ttk geir -i examples/case_store/geir/graph_cases.csv --validate

# 端到端执行（golden 插件按整图计算逻辑编写）
python3 -m ttk geir -i examples/case_store/geir/graph_cases.csv --plugin examples/case_store/geir/golden.py
```

融合触发情况通过结果列 `fusion_pass_details` 确认，该列按编译模式组装各 pass 的命中与生效计数（如 `cst:NA,dyn:MulAddNPass:hit=1,effect=1`），未执行的模式不出段，无模式执行时为 NA。用例写法见 [GEIR 用例编写 · 图融合Pass](./geir_case_writing_guide.md#四图融合pass)，详细说明见 [GEIR 图融合Pass](../reference/geir_graph_mode.md)。
