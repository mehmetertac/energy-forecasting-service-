"""CLI: write docker/demo-store/forecasts.db for cloud deployments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from energy_forecasting.serving.demo_export import default_demo_store_path, export_demo_store


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=default_demo_store_path())
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    try:
        path = export_demo_store(out_path=args.out, source_db=args.source, force_synthetic=args.synthetic)
    except Exception as exc:
        print(f"export_demo_store failed: {exc}", file=sys.stderr)
        return 1

    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())