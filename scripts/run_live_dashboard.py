from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.dashboard import run_live_dashboard


def main() -> None:
    run_live_dashboard(PROJECT_ROOT, host="127.0.0.1", port=8050, debug=False)


if __name__ == "__main__":
    main()
