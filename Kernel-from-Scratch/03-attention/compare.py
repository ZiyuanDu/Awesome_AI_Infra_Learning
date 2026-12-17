"""同输入、同精度横评。--all 加入因果和分页，--long 增加长序列。"""
import argparse
from pathlib import Path

import torch

from bench_attention import compare_dense
from bench_paged import bench_paged


ROOT = Path(__file__).resolve().parent
DENSE = {
    "Naive": ROOT / "01-naive/bench.py",
    "V1": ROOT / "02-flash-v1/bench.py",
    "V2": ROOT / "03-flash-v2/bench.py",
    "V3": ROOT / "04-flash-v3/bench.py",
    "V4": ROOT / "05-flash-v4/bench.py",
}
CAUSAL = {"Causal": ROOT / "06-causal-attention/bench.py"}
PAGED = ROOT / "07-paged-kv-attention/bench.py"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="同时测试因果前向和分页解码")
    parser.add_argument("--long", action="store_true", help="增加 8K/16K 前向和长 KV 场景")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("需要可用的 CUDA GPU 和 CUDA 版 PyTorch")
    print(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.__version__, flush=True)
    compare_dense(DENSE, long=args.long)
    for dtype in (torch.float16, torch.bfloat16):
        compare_dense({"V4": DENSE["V4"]}, dtype, long=args.long)
    if args.all:
        for dtype in (torch.float32, torch.float16):
            compare_dense(CAUSAL, dtype, causal=True, long=args.long)
        bench_paged(PAGED, long=args.long)
