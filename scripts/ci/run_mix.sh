#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# run_mix.sh —— 混合用例（cases_mix.csv）通路
#
# 用例来自 examples/case_store/<channel>/cases_mix.csv；
# golden/plugin 由同目录 mix_sources.json 描述的算子仓提供。
#
# 用法:
#   ./run_mix.sh                 # 跑所有存在 cases_mix.csv 的通道
#   ./run_mix.sh aclnn           # 只跑 ACLNN 混合用例
#   ./run_mix.sh e2e-torch       # 只跑 E2E torch 混合用例
#   ./run_mix.sh aclnn e2e-torch # 两个通道都跑
#   ./run_mix.sh --dry-run       # 只打印命令
#
# 环境变量:
#   MIX_SITE                     独立安装 cann_ops_transformer 的目录（默认 /tmp/ttk_mix_site）
#
# 日志/结果:
#   log/<mode>/<case>/ttk.log             TTK 原始 per-case 日志
#   log/mix/<channel>/result.csv          TTK 结果表（check_results 以此判定 mix 用例）
#   log/mix/run_mixes.txt                 本轮实际跑过的 channel
# =============================================================================
set -o pipefail

_SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$_SDIR/_common.sh"

usage() {
    cat <<'EOF'
用法: ./run_mix.sh [channel...] [--dry-run]
  channel: aclnn | e2e-torch；不传则跑所有存在 cases_mix.csv 的通道
EOF
}

ARGS=()
for a in "$@"; do
    case "$a" in
        --dry-run) DRY_RUN=1 ;;
        -h|--help) usage; exit 0 ;;
        *) ARGS+=("$a") ;;
    esac
done

channel_case_dir() {
    case "$1" in
        aclnn)      echo aclnn ;;
        e2e-torch)  echo e2e ;;
        *) return 1 ;;
    esac
}

channel_mode() {
    case "$1" in
        aclnn)      echo aclnn ;;
        e2e-torch)  echo e2e ;;
        *) return 1 ;;
    esac
}

channel_python() {
    case "$1" in
        aclnn)      echo "${ci_python:-${TORCHNPU_ENV:-$HOME/miniconda3/envs/torchnpu}/bin/python}" ;;
        e2e-torch)  echo "${TORCH_PY:-/usr/bin/python3}" ;;
        *) return 1 ;;
    esac
}

CHANNELS=("${ARGS[@]}")
if [ "${#CHANNELS[@]}" -eq 0 ]; then
    CHANNELS=()
    [ -f "$REPO_ROOT/examples/case_store/aclnn/cases_mix.csv" ] && CHANNELS+=(aclnn)
    [ -f "$REPO_ROOT/examples/case_store/e2e/cases_mix.csv" ] && CHANNELS+=(e2e-torch)
fi
[ "${#CHANNELS[@]}" -gt 0 ] || die "未找到任何 cases_mix.csv"

# 非 channel 的位置参数按“不支持的分组/参数”处理，和兄弟 run_*.sh 的 exit 2 契约一致，
# 供 run_affected.sh 记为 SKIPPED，而不是把无关失败算到冒烟头上。
for ch in "${CHANNELS[@]}"; do
    if ! channel_case_dir "$ch" >/dev/null; then
        echo "[ERROR] 未知 mix 通道/分组: ${ch}（支持 aclnn / e2e-torch）" >&2
        usage >&2
        exit 2
    fi
done

source_cann
cd "$REPO_ROOT" || die "无法进入仓库根目录: $REPO_ROOT"
mkdir -p "$REPO_ROOT/log/mix"

# 独立安装目录：避免 pip 污染标准 aclnn/e2e 共用的解释器
export MIX_SITE="${MIX_SITE:-/tmp/ttk_mix_site}"
mkdir -p "$MIX_SITE"

# Use the CI Torch environment for ACLNN mix and for building mix wheels.
ci_site="${PYENV_CI:-}"
ci_python=""
if [[ "${ATOMGIT_ACTIONS:-}" == true && "$ci_site" == */lib/python3.12/site-packages ]]; then
    ci_python="${ci_site%/lib/python3.12/site-packages}/bin/python3"
    [ -x "$ci_python" ] || ci_python=""
fi

if [ -n "$ci_python" ] && [ "$DRY_RUN" != "1" ]; then
    "$ci_python" -m pip install -q 'pandas==2.2.3' \
        || die "mix 冒烟的 pandas 依赖安装失败"
fi

for ch in "${CHANNELS[@]}"; do
    case_dir="$(channel_case_dir "$ch")"
    mode="$(channel_mode "$ch")"
    py="$(channel_python "$ch")"
    CASES="$REPO_ROOT/examples/case_store/${case_dir}/cases_mix.csv"

    check_file "$CASES"
    check_exec "$py"
    export PATH="$(dirname "$py"):$PATH"

    if [ "$ch" = "e2e-torch" ]; then
        PYENV_CI="${PYENV_CI:-$HOME/pyenv_ci/site-packages}"
        check_dir "$PYENV_CI"
        export PYTHONPATH="${MIX_SITE}:${PYENV_CI}"
        export PATH="$HOME/.local/bin:$PATH"
    else
        export PYTHONPATH="${MIX_SITE}${PYTHONPATH:+:$PYTHONPATH}"
        if [ -n "$ci_python" ]; then
            # Supply missing TBE dependencies within the ACLNN mix environment.
            aclnn_site="${MIX_SITE}/aclnn"
            export PYTHONPATH="${aclnn_site}:${PYTHONPATH}"
            if [ "$DRY_RUN" != "1" ]; then
                missing_deps=()
                for dependency in attrs==26.1.0 decorator==5.3.1 psutil==7.2.2 scipy==1.13.1; do
                    if ! "$py" -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)' \
                        "${dependency%%==*}"; then
                        missing_deps+=("$dependency")
                    fi
                done
                if [ "${#missing_deps[@]}" -gt 0 ]; then
                    "$py" -m pip install --target "$aclnn_site" --no-deps "${missing_deps[@]}" \
                        || die "ACLNN mix 的 TBE 依赖安装失败"
                fi
            fi
        fi
    fi

    export MIX_PYTHON="$py"
    export MIX_CONFIG_PYTHON="${MIX_CONFIG_PYTHON:-$py}"

    if [ "$DRY_RUN" = "1" ]; then
        plugin="<from examples/case_store/${case_dir}/mix_sources.json>"
    else
        plugin="$(MIX_BUILD_PYTHON="${MIX_BUILD_PYTHON:-$ci_python}" bash "$_SDIR/prepare_mix_assets.sh" "$ch")" \
            || die "${ch} 的 mix 资产准备失败"
        [ -n "$plugin" ] || die "${ch} 未获取到 --plugin 路径"
    fi
    export MIX_PLUGIN="$plugin"

    # 结果 CSV 作为 mix 通路的判定来源：部分插件会改写 logging handler，
    # per-case ttk.log 不一定有 STATUS；result.csv 的 precision_status 稳定可用。
    result_dir="$REPO_ROOT/log/mix/${ch}"
    mkdir -p "$result_dir"
    result_csv="$result_dir/result.csv"
    [ "$DRY_RUN" = "1" ] || rm -f "$result_csv"

    run_step "Mix ${ch}：$(basename "$CASES")（--plugin 来自 mix_sources.json）" \
        "$py" -m ttk "$mode" -i "$CASES" -o "$result_csv" --plugin "$plugin" "${EXTRA[@]}"

    echo "$ch" >> "$REPO_ROOT/log/mix/run_mixes.txt"
done

if [ -f "$REPO_ROOT/log/mix/run_mixes.txt" ]; then
    sort -u -o "$REPO_ROOT/log/mix/run_mixes.txt" "$REPO_ROOT/log/mix/run_mixes.txt"
fi

summary
