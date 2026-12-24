"""Compatibility entry point using the shared split_raw implementation."""
from pathlib import Path
import sys

if __name__ == "__main__":
    config = Path(__file__).resolve().parent
    sys.path.insert(0, str(config.parents[1] / "scripts"))
    from split_raw import main
    sys.argv.insert(1, config.name.split("_", 2)[2])
    main()
