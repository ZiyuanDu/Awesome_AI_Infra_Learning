import ctypes
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.utils.benchmark import Timer


def load_solver(bench_file, *parameter_types):
    """Build one solve.cu and expose its device-pointer interface to Python."""
    folder = Path(bench_file).resolve().parent
    toolkit = os.environ.get("CUDA_HOME")
    nvcc = str(Path(toolkit) / "bin" / "nvcc") if toolkit else "nvcc"
    compiler = os.environ.get("CUDACXX") or shutil.which("clang++") or nvcc
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("These kernels use the default CUDA stream")
    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    parameters = ", ".join(f"{kind} arg{i}" for i, kind in enumerate(parameter_types))
    arguments = ", ".join(f"arg{i}" for i in range(len(parameter_types)))

    if Path(compiler).name.startswith("clang"):
        flags = [f"--cuda-gpu-arch={arch}", "-fPIC"]
        nvcc = shutil.which("nvcc")
        if toolkit is None and nvcc:
            toolkit = Path(nvcc).resolve().parent.parent
        if toolkit:
            flags.append(f"--cuda-path={toolkit}")
    else:
        flags = [f"-arch={arch}", "-Xcompiler=-fPIC"]

    with TemporaryDirectory(prefix="cuda-reduce-") as temporary:
        source = Path(temporary) / "entry.cu"
        library = source.with_suffix(".so")
        source.write_text(
            '#include "solve.cu"\n'
            f'extern "C" void run({parameters}) {{ solve({arguments}); }}\n'
        )
        subprocess.run(
            [compiler, *flags, "-O3", "-std=c++17", "-shared", "-I", str(folder),
             str(source), "-o", str(library)],
            check=True,
        )
        entry = ctypes.CDLL(str(library)).run
        entry.argtypes = [
            ctypes.c_void_p if kind.endswith("*") else ctypes.c_int for kind in parameter_types
        ]
        entry.restype = None

    def solve(*args):
        entry(*(arg.data_ptr() if isinstance(arg, torch.Tensor) else arg for arg in args))

    return solve


def compare_time(shape, custom, reference):
    """Report synchronized per-call wall time, including Python dispatch."""
    def time_us(fn):
        return Timer("fn()", globals={"fn": fn}).blocked_autorange(min_run_time=0.15).median * 1e6

    print(f"{shape:>16}  CUDA {time_us(custom):8.2f} us  PyTorch {time_us(reference):8.2f} us")
