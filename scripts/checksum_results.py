"""Saves a checksum for every result file, or checks if any file has changed since then.

run_all.py already does the saving at the end of a run.

Usage: uv run python scripts/checksum_results.py --dir results/main [--verify]
Exit code: 0 = everything fine, 1 = a file is missing or has changed.
"""

from __future__ import annotations

import argparse
import sys

from opssat_xai.io import CHECKSUM_FILE, resolve, verify_checksums, write_checksums


def main(argv: list[str] | None = None) -> int:
    """Write the checksums, or check them with --verify."""
    parser = argparse.ArgumentParser(description="Write or verify CHECKSUMS.txt for a results tree.")
    parser.add_argument("--dir", required=True, help="results/<run_name>")
    parser.add_argument("--verify", action="store_true", help="verify instead of write")
    args = parser.parse_args(argv)
    root = resolve(args.dir)
    if not root.is_dir():
        print(f"{root} is not a directory", file=sys.stderr)
        return 2
    if args.verify:
        if not (root / CHECKSUM_FILE).exists():
            print(f"{root / CHECKSUM_FILE} not found", file=sys.stderr)
            return 2
        bad = verify_checksums(root)
        for rel in bad:
            print(f"CHANGED OR MISSING  {rel}")
        print(f"{len(bad)} file(s) differ from {CHECKSUM_FILE}")
        return 1 if bad else 0
    out = write_checksums(root)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
