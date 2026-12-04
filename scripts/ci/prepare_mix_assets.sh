#!/bin/bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

# =============================================================================
# prepare_mix_assets.sh —— 为 cases_mix.csv 准备算子仓 golden 插件
#
# 用法:
#   prepare_mix_assets.sh <aclnn|e2e-torch>
#
# 输入:
#   examples/case_store/<channel>/mix_sources.json
#
# 输出(stdout):
#   --plugin 使用的逗号分隔路径（各算子仓 tests 目录）
#
# 环境变量:
#   MIX_PYTHON         运行用例/安装 whl 的解释器（默认 python3）
#   MIX_BUILD_PYTHON   构建 whl 的解释器（默认优先 TORCHNPU_ENV，其次 MIX_PYTHON）
#   MIX_CONFIG_PYTHON  解析 JSON 的解释器（默认 python3）
#   MIX_REPO_CACHE     算子仓 clone 缓存目录（默认 /tmp/ttk_mix_repos）
#   MIX_SITE           whl 独立安装目录（默认 /tmp/ttk_mix_site，避免污染共享解释器）
# =============================================================================
set -o pipefail

_SDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=./_common.sh
source "$_SDIR/_common.sh"

CHANNEL="${1:?usage: prepare_mix_assets.sh <aclnn|e2e-torch>}"
case "$CHANNEL" in
    aclnn)      CASE_DIR="aclnn" ;;
    e2e-torch)  CASE_DIR="e2e" ;;
    *) echo "[ERROR] 未知 mix 通路: ${CHANNEL}（支持 aclnn / e2e-torch）" >&2; exit 2 ;;
esac

CONFIG="$REPO_ROOT/examples/case_store/${CASE_DIR}/mix_sources.json"
[ -f "$CONFIG" ] || { echo "[ERROR] mix 配置不存在: ${CONFIG}" >&2; exit 1; }

MIX_PYTHON="${MIX_PYTHON:-python3}"
MIX_CONFIG_PYTHON="${MIX_CONFIG_PYTHON:-python3}"
CACHE_DIR="${MIX_REPO_CACHE:-/tmp/ttk_mix_repos}"
MIX_SITE="${MIX_SITE:-/tmp/ttk_mix_site}"
mkdir -p "$CACHE_DIR" "$MIX_SITE"
export PYTHONPATH="${MIX_SITE}${PYTHONPATH:+:$PYTHONPATH}"

log() { echo "[mix-assets][$(date '+%F %T')] $*" >&2; }
die() { echo "[mix-assets][ERROR] $*" >&2; exit 1; }

# ---- 解析配置：字段用 \x1f 分隔，避免空字段在 IFS 空白下被吞掉导致左移 ----
PLAN="$("$MIX_CONFIG_PYTHON" - "$CONFIG" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as fh:
    cfg = json.load(fh)

sep = "\x1f"
for src in cfg.get("sources") or []:
    repo = (src.get("repo") or "").strip()
    ref = (src.get("ref") or "master").strip()
    tests = src.get("tests_paths") or []
    print(sep.join(["source", repo, ref, ",".join(tests)]))

py = cfg.get("python") or {}
print(sep.join(["python", (py.get("module") or "").strip(), (py.get("build_cmd") or "").strip()]))
PY
)" || die "解析配置失败: ${CONFIG}"

PLUGINS=""
FIRST_REPO_DIR=""
MODULE=""
BUILD_CMD=""

while IFS=$'\x1f' read -r kind a b c; do
    [ -z "$kind" ] && continue
    case "$kind" in
        source)
            repo="$a"; ref="$b"; tests_csv="$c"
            [ -n "$repo" ] || die "配置缺少 repo"
            key="$(printf '%s@%s' "$repo" "$ref" | md5sum | cut -c1-12)"
            repo_dir="${CACHE_DIR}/${key}"
            if [ ! -d "$repo_dir/.git" ]; then
                log "clone ${repo}@${ref} -> ${repo_dir}"
                rm -rf "$repo_dir"
                if ! git clone --depth 1 -b "$ref" "$repo" "$repo_dir" >&2 2>&1; then
                    log "按分支 clone 失败，尝试按 commit/tag checkout"
                    git clone --depth 1 "$repo" "$repo_dir" >&2 2>&1 \
                        || die "clone 失败: ${repo}@${ref}"
                    if git -C "$repo_dir" fetch --depth 1 origin "$ref" >&2 2>&1; then
                        git -C "$repo_dir" checkout --detach FETCH_HEAD >&2 2>&1 || true
                    elif git -C "$repo_dir" rev-parse --verify --quiet "${ref}^{commit}" >/dev/null 2>&1; then
                        git -C "$repo_dir" checkout --detach "$ref" >&2 2>&1 || true
                    else
                        die "无法获取 ref: ${repo}@${ref}"
                    fi
                fi
            else
                # 分支/tag 可能移动：显式刷新，避免缓存过期（commit ref 刷新失败则沿用缓存）
                log "刷新缓存: ${repo_dir} (${ref})"
                if git -C "$repo_dir" fetch --depth 1 origin "$ref" >&2 2>&1; then
                    git -C "$repo_dir" checkout --detach FETCH_HEAD >&2 2>&1 || true
                elif git -C "$repo_dir" rev-parse --verify --quiet "${ref}^{commit}" >/dev/null 2>&1; then
                    git -C "$repo_dir" checkout --detach "$ref" >&2 2>&1 || true
                else
                    log "[WARN] 刷新失败，沿用已有缓存: ${repo_dir}"
                fi
            fi
            [ -n "$FIRST_REPO_DIR" ] || FIRST_REPO_DIR="$repo_dir"
            IFS=',' read -r -a tests_arr <<< "$tests_csv"
            for tests_path in "${tests_arr[@]}"; do
                [ -z "$tests_path" ] && continue
                plugin_dir="${repo_dir}/${tests_path}"
                [ -d "$plugin_dir" ] || die "tests 目录不存在: ${plugin_dir}"
                [ -f "${plugin_dir}/assets/spec.py" ] || log "[WARN] 未找到 assets/spec.py: ${plugin_dir}"
                if [ -z "$PLUGINS" ]; then PLUGINS="$plugin_dir"; else PLUGINS="${PLUGINS},${plugin_dir}"; fi
            done
            ;;
        python)
            MODULE="$a"; BUILD_CMD="$b"
            ;;
    esac
done <<< "$PLAN"

[ -n "$PLUGINS" ] || die "未解析到任何 tests 目录: ${CONFIG}"

# ---- Python 侧依赖：已可导入则不动；缺失时优先复用已有 whl，否则构建后装到 MIX_SITE ----
module_importable() {
    "$MIX_PYTHON" - "$MODULE" <<'PY' >/dev/null 2>&1
import importlib
import sys
importlib.import_module(sys.argv[1])
PY
}

find_whl() {
    find "$1" -maxdepth 4 -name '*.whl' 2>/dev/null | head -n 1
}

if [ -n "$MODULE" ]; then
    if module_importable; then
        log "Python 模块已存在: ${MODULE}"
    else
        log "Python 模块缺失: ${MODULE}"
        [ -n "$BUILD_CMD" ] || die "缺少 ${MODULE}，且未配置 python.build_cmd"
        [ -n "$FIRST_REPO_DIR" ] || die "缺少 ${MODULE}，且没有可编译的算子仓"

        whl="$(find_whl "$FIRST_REPO_DIR")"
        if [ -n "$whl" ]; then
            log "复用已构建 whl: ${whl}"
        else
            # 复用 aclnn 通道的解释器构建（其通常带 build 包）；whl 为 py3-none-any，
            # 构建一次即可安装到其他通道的 MIX_SITE，避免二次构建。
            BUILD_PY="${MIX_BUILD_PYTHON:-}"
            if [ -z "$BUILD_PY" ] && [ -n "${TORCHNPU_ENV:-}" ]; then
                [ -x "${TORCHNPU_ENV}/bin/python" ] && BUILD_PY="${TORCHNPU_ENV}/bin/python"
            fi
            [ -n "$BUILD_PY" ] && [ -x "$BUILD_PY" ] || BUILD_PY="$MIX_PYTHON"
            # python -m build 会被仓库根 build/ 目录遮蔽，构建前清理
            rm -rf "$FIRST_REPO_DIR/build" "$FIRST_REPO_DIR/torch_extension/build"
            build_pythonpath="${MIX_SITE}/build-tools:${PYTHONPATH}"
            if ! PYTHONPATH="$build_pythonpath" "$BUILD_PY" -c "import build" >/dev/null 2>&1; then
                log "在 mix 隔离目录安装 build: ${BUILD_PY}"
                "$BUILD_PY" -m pip install --quiet --target "${MIX_SITE}/build-tools" build >&2 2>&1 \
                    || die "mix 构建依赖 build 安装失败"
            fi
            log "执行构建命令: ${BUILD_CMD} (cwd=${FIRST_REPO_DIR}, python=${BUILD_PY})"
            ( cd "$FIRST_REPO_DIR" && PYTHONPATH="$build_pythonpath" PATH="$(dirname "$BUILD_PY"):${PATH}" bash -c "$BUILD_CMD" ) >&2 2>&1 \
                || die "构建失败: ${BUILD_CMD}"
            whl="$(find_whl "$FIRST_REPO_DIR")"
            [ -n "$whl" ] || die "构建完成但未找到 whl: ${FIRST_REPO_DIR}"
        fi

        log "安装 whl 到独立目录: ${MIX_SITE} (${whl})"
        "$MIX_PYTHON" -m pip install --target "$MIX_SITE" --no-deps --force-reinstall "$whl" >&2 2>&1 \
            || die "安装 whl 失败: ${whl}"
        module_importable || die "安装后仍无法导入 ${MODULE}"
    fi
fi

log "MIX_PLUGIN=${PLUGINS}"
export MIX_PLUGIN="$PLUGINS"
printf '%s\n' "$PLUGINS"
