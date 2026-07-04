from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from fxmm.dashboard import build_dashboard_data, render_dashboard_html


OUTPUT_PATH = PROJECT_ROOT / "dashboard" / "fxmm_dashboard.html"


def main() -> None:
    data = build_dashboard_data(PROJECT_ROOT)
    html = render_dashboard_html(data)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html, encoding="utf-8")
    print(f"dashboard={OUTPUT_PATH}")
    print(f"final_pnl={data['trading']['final_pnl']:.2f}")
    print(f"event_rows={len(data['events']['rows'])}")
    print(f"regimes={len(data['ml']['regimes'])}")


if __name__ == "__main__":
    main()
