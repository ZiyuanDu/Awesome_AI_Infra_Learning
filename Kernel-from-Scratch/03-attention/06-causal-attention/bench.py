from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_attention import compare_dense


if __name__ == "__main__":
    for dtype in (torch.float32, torch.float16):
        compare_dense({"Causal": __file__}, dtype, causal=True)
