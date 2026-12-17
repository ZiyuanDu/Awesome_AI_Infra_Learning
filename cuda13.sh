#!/usr/bin/env bash
# Run as a subprocess so the caller's Python and CUDA settings stay intact.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

die() { echo "$*" >&2; exit 1; }
case ${1:-} in
    -h|--help)
        echo "用法: ./cuda13.sh [--setup | 脚本.py [参数...]]"
        echo "默认验证 Vector Add、Row Softmax 和 Attention。--setup 仅准备 Python 环境。"
        exit 0 ;;
    --setup) [[ $# == 1 ]] || die "--setup 不接受其他参数" ;;
    "") ;;
    *) [[ -f $1 ]] || die "找不到脚本 $1，请使用相对仓库根目录的路径" ;;
esac

if [[ ${1:-} != --setup ]]; then
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
    export CUDACXX="$CUDA_HOME/bin/nvcc"
    export PYTORCH_NVCC="$CUDACXX"
    [[ -x $CUDACXX ]] || die "找不到 $CUDACXX，请用 CUDA_HOME 指定 CUDA 13.0 Toolkit 目录"
    version=$("$CUDACXX" --version)
    echo "$CUDACXX · ${version##*release }"
    [[ $version == *"release 13.0,"* ]] || die "需要 nvcc 13.0，请检查 CUDA_HOME"
    export PATH="$CUDA_HOME/bin:$PATH"
    command -v "${CXX:-c++}" >/dev/null || die "需要 C++ 编译器，请安装或加载 GCC/G++"
fi

unset PYTHONHOME PYTHONPATH VIRTUAL_ENV
if ! command -v uv >/dev/null; then
    # Bootstrap only inside this checkout, including when launched from Conda.
    if [[ ! -x .cache/uv/bin/uv ]]; then
        python3 -m pip install --no-deps --target "$PWD/.cache/uv" uv ||
            die "无法安装项目内的 uv，请先安装 uv 或提供带 pip 的 python3"
    fi
    export PATH="$PWD/.cache/uv/bin:$PATH"
fi

venv="$PWD/.venv-cu130"
if [[ ! -e $venv ]]; then
    uv venv --python 3.12 "$venv"
fi
[[ -f $venv/pyvenv.cfg && -x $venv/bin/python ]] || die "$venv 不是有效的虚拟环境"
python="$venv/bin/python"
uv pip install --python "$python" --index https://download.pytorch.org/whl/cu130 \
    'torch==2.11.0+cu130' ninja setuptools numpy
[[ ${1:-} != --setup ]] || exit 0

export PATH="$venv/bin:$PATH" VIRTUAL_ENV="$venv"
export TORCH_EXTENSIONS_DIR="$venv/torch_extensions"
"$python" - "${1:-}" <<'PY'
import sys
import torch

if torch.version.cuda != "13.0":
    sys.exit(f"需要 PyTorch cu130，当前 CUDA 版本为 {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit("PyTorch 无法使用 GPU，请检查 nvidia-smi、CUDA_VISIBLE_DEVICES 和 GPU 作业分配")
major, minor = torch.cuda.get_device_capability()
print(f"PyTorch {torch.__version__} · {torch.cuda.get_device_name()} · sm_{major}{minor}")
if not sys.argv[1] and major < 8:
    sys.exit("完整 Attention 测试需要 SM 8.0 及以上，可单独运行其他算子")
PY

if (( $# )); then
    exec "$python" "$@"
fi

"$python" Kernel-from-Scratch/01-element-wise/01-vector-add/bench.py
"$python" Kernel-from-Scratch/02-reduce/04-row-softmax/bench.py
"$python" Kernel-from-Scratch/03-attention/compare.py --all
echo "CUDA 13.0 验证通过"
