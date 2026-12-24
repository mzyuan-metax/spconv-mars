#!/usr/bin/env bash
# spconv-mars 依赖安装（离线感知）。
#
# 用法:
#   bash mars/scripts/install_deps.sh [venv_python] [wheelhouse_dir]
#
# 默认 venv_python=/home/test/venv-spconv/bin/python（真机口径），
# wheelhouse 缺省时依次尝试 /home/test/spconv-deps 与脚本同级 ../wheelhouse。
# 离线机一律 --no-index --find-links；在线环境自动回退 PyPI。
set -eu
PY="${1:-/home/test/venv-spconv/bin/python}"
WHL="${2:-}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQ="$HERE/../requirements.txt"

if [ -z "$WHL" ]; then
    for cand in /home/test/spconv-deps "$HERE/../wheelhouse"; do
        [ -d "$cand" ] && WHL="$cand" && break
    done
fi

if [ -n "$WHL" ] && [ -d "$WHL" ]; then
    echo "[install_deps] offline mode: wheelhouse=$WHL"
    "$PY" -m pip install --no-index --find-links "$WHL" -r "$REQ"
else
    echo "[install_deps] no wheelhouse found; falling back to PyPI"
    "$PY" -m pip install -r "$REQ"
fi
echo "[install_deps] done"