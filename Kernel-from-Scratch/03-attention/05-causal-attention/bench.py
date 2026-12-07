from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_attention import bench_dense


if __name__ == "__main__":
    bench_dense(__file__, causal=True)
