"""Stratified 50-sample pilot over all three public benchmarks."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from thermoharness.scripts.run_benchmark import parser, run


def main():
    p = parser()
    p.set_defaults(dataset="pilot")
    a = p.parse_args()
    if a.dataset != "pilot" or a.limit is not None:
        p.error("the pilot uses fixed allocations of 16 DV, 17 RGB-Th and 17 grounding samples")
    asyncio.run(run(a))


if __name__ == "__main__":
    main()
