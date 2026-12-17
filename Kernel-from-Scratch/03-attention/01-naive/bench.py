from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_attention import compare_dense


if __name__ == "__main__":
    compare_dense({"Naive": __file__})
