import ctypes
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import torch
from torch.utils.benchmark import Timer


def load_solver(bench_file, *parameter_types, source_name="solve.cu"):
    folder = Path(bench_file).resolve().parent

    major, minor = torch.cuda.get_device_capability()
    arch = f"sm_{major}{minor}"
    
    cuda_home = os.getenv("CUDA_HOME")
    nvcc = str(Path(cuda_home) / "bin" / "nvcc") if cuda_home else "nvcc"
    compiler = os.getenv("CUDACXX") or shutil.which("clang++") or nvcc 

    if Path(compiler).name.startswith("clang"):
        flags = [f"--cuda-gpu-arch={arch}", "-fPIC"]
        if cuda_home:
            flags.append(f"--cuda-path={cuda_home}")
    else:
        flags = [f"-arch={arch}", "-Xcompiler=-fPIC"]

    names = [f"arg{i}" for i in range(len(parameter_types))]
    params = ", ".join(f"{kind} {name}" for kind, name in zip(parameter_types, names))

    with TemporaryDirectory() as temp:
        source = Path(temp) / "entry.cu"
        library = source.with_suffix(".so")
        source.write_text(
            f'#include "{source_name}"\n'
            f'extern "C" void run({params}) {{ solve({", ".join(names)}); }}\n'
        )
        subprocess.run(
            [compiler, *flags, "-O3", "-std=c++17", "-shared", 
            "-I", str(folder), str(source), "-o", str(library)],
            check=True,
        )
        run = ctypes.CDLL(str(library)).run

    run.argtypes = [
        ctypes.c_void_p if kind.endswith("*") else ctypes.c_int
        for kind in parameter_types
    ]
    run.restype = None

    def solve(*args):
        run(*(arg.data_ptr() if isinstance(arg, torch.Tensor) else arg for arg in args))

    return solve


def compare_time(shape, custom, reference):
    def time_us(fn):
        timer = Timer("fn()", globals={"fn": fn})
        return timer.blocked_autorange().median * 1e6

    print(f"{shape:>16}  CUDA {time_us(custom):8.2f} us  PyTorch {time_us(reference):8.2f} us")
