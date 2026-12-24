"""Compatibility entry point using the shared train_online implementation."""
from pathlib import Path
import sys

if __name__ == "__main__":
    config = Path(__file__).resolve().parent
    sys.path.insert(0, str(config.parents[1] / "scripts"))
    from train_online import main
    sys.argv[1:1] = ["--config-dir", str(config), "--head", "10_1e4", "--mode", "independent", "--exp-dir", "."]
    main()
