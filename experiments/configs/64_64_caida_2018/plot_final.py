"""Compatibility entry point using the shared score_blocks implementation."""
from pathlib import Path
import sys

if __name__ == "__main__":
    config = Path(__file__).resolve().parent
    sys.path.insert(0, str(config.parents[1] / "scripts"))
    from score_blocks import main
    # Supply explicit --exp-dir, --raw-dir, --trace and --out-dir.
    main()
