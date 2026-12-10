"""Convert a Gemulator checkpoint to little-endian FP32."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gemulator.ai.mcts.checkpoint import binary_model_bytes, deployment_bytes, read_state
from gemulator.ai.mcts.model import ModelWeights
from gemulator.ai.training.files import atomic_write_bytes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Destination ending in .bin or .bin.gz")
    args = parser.parse_args()
    if args.output.name.endswith(".bin.gz"):
        data = deployment_bytes(args.source)
    elif args.output.suffix == ".bin":
        data = binary_model_bytes(ModelWeights.from_dict(read_state(args.source)))
    else:
        parser.error("Output must end in .bin or .bin.gz.")
    atomic_write_bytes(args.output, data)


if __name__ == "__main__":
    main()
