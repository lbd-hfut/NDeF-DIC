"""Generate the six cases if needed, run each in isolation and export the PDF."""

import argparse
import subprocess
import sys
from pathlib import Path

from specimens import LAYOUTS

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/six"))
    parser.add_argument("--output", type=Path, default=Path("results/six"))
    args = parser.parse_args()
    cases = [Path(name) / layout for name, layouts in LAYOUTS.items() for layout in layouts]
    if not args.data.exists():
        subprocess.run([sys.executable, HERE / "generate.py", "--out", args.data], check=True)
    for case in cases:
        if not (args.data / case / "ground_truth/measurement_mask.npz").exists():
            parser.error(f"Incomplete dataset in {args.data}. Use a fresh --data directory.")
    for case in cases:
        print("Solving", case, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "ndef_dic",
                "--case",
                args.data / case,
                "--output",
                args.output / case,
            ],
            check=True,
        )
    subprocess.run(
        [sys.executable, HERE / "report.py", args.output, args.output / "report"], check=True
    )


if __name__ == "__main__":
    main()
