from html import escape
import json
from math import isfinite


def _fmt(value: float | int | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float) and not isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _polyline(values: list[float], width: int = 520, height: int = 120) -> str:
    if not values:
        return ""
    low = min(values)
    high = max(values)
    span = high - low or 1.0
    x_step = width / max(1, len(values) - 1)
    points = []
    for index, value in enumerate(values):
        x = index * x_step
        y = height - ((value - low) / span) * height
        points.append(f"{x:.1f},{y:.1f}")
    zero_y = height - ((0.0 - low) / span) * height
    return (
        f'<svg class="line-chart" viewBox="0 0 {width} {height}" role="img" aria-label="PnL path">'
        f'<line x1="0" y1="{zero_y:.1f}" x2="{width}" y2="{zero_y:.1f}" class="zero-line"/>'
        f'<polyline points="{" ".join(points)}" class="pnl-line"/>'
        "</svg>"
    )


def _depth_rows(levels: list[dict], side: str) -> str:
    if not levels:
        return '<div class="depth-row muted">No depth</div>'
    max_qty = max(level["quantity"] for level in levels) or 1.0
    rows = []
    for level in levels:
        width = min(100.0, 100.0 * level["quantity"] / max_qty)
        own = " own" if level["has_own_order"] else ""
        rows.append(
            f'<div class="depth-row {side}{own}">'
            f'<span>{_fmt(level["price"], 4)}</span>'
            f'<span class="depth-bar"><i style="width:{width:.1f}%"></i></span>'
            f'<span>{_fmt(level["quantity"], 0)}</span>'
            "</div>"
        )
    return "".join(rows)


def _metric(label: str, value: str) -> str:
    return f'<div class="metric"><span>{escape(label)}</span><strong>{escape(value)}</strong></div>'


def _flow_diagram(pricing: dict, ml: dict, trading: dict) -> str:
    return f"""
        <div class="wire-flow">
          <div class="flow-node">
            <span>1</span>
            <b>Option Inputs</b>
            <small>spot {_fmt(pricing.get("inputs", {}).get("spot"), 4)} / vol {_pct(pricing.get("inputs", {}).get("volatility"))}</small>
          </div>
          <div class="wire"></div>
          <div class="flow-node">
            <span>2</span>
            <b>GK Fair Value</b>
            <small>price {_fmt(pricing["option_price"], 4)} / delta {_fmt(pricing["delta"], 3)}</small>
          </div>
          <div class="wire"></div>
          <div class="flow-node">
            <span>3</span>
            <b>Vol Smile</b>
            <small>25D put / ATM / 25D call</small>
          </div>
          <div class="wire"></div>
          <div class="flow-node">
            <span>4</span>
            <b>Order Book</b>
            <small>bid {_fmt(trading["best_bid"], 4)} / ask {_fmt(trading["best_ask"], 4)}</small>
          </div>
          <div class="wire"></div>
          <div class="neuron-node">
            <div class="neuron-core">{_fmt(ml["roc_auc"], 2)}</div>
            <b>ML Classifier</b>
            <small>toxic-flow probability</small>
          </div>
          <div class="wire"></div>
          <div class="flow-node">
            <span>6</span>
            <b>Quote + PnL</b>
            <small>live pnl {_fmt(trading["final_pnl"])}</small>
          </div>
        </div>
    """


def _pricing_steps(pricing: dict) -> str:
    inputs = pricing.get("inputs", {})
    steps = [
        ("Spot", _fmt(inputs.get("spot"), 4)),
        ("Strike", _fmt(inputs.get("strike"), 4)),
        ("Vol", _pct(inputs.get("volatility"))),
        ("Expiry", f"{_fmt(inputs.get('time_to_expiry_days'), 0)}d"),
        ("d1", _fmt(pricing.get("d1"), 4)),
        ("d2", _fmt(pricing.get("d2"), 4)),
        ("Fair Value", _fmt(pricing["option_price"], 4)),
    ]
    return "".join(f'<div class="calc-step"><span>{escape(label)}</span><b>{escape(value)}</b></div>' for label, value in steps)


def _regime_rows(rows: list[dict]) -> str:
    return "".join(
        "<tr>"
        f"<td>{escape(row['name'])}</td>"
        f"<td>{_fmt(row['baseline_pnl'])}</td>"
        f"<td>{_fmt(row['model_pnl'])}</td>"
        f"<td>{_fmt(row['pnl_diff'])}</td>"
        f"<td>{_pct(row['outperformed_rate'])}</td>"
        f"<td>{_fmt(row['model_quotes'], 1)}</td>"
        f"<td>{_fmt(row['model_toxic_probability'], 3)}</td>"
        "</tr>"
        for row in rows
    )


def _backtest_strategy_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr><td colspan="7">No backtest strategy rows available.</td></tr>'
    return "".join(
        "<tr>"
        f"<td>{escape(row['name'])}</td>"
        f"<td>{_fmt(row['mean_final_pnl'], 2)}</td>"
        f"<td>{_fmt(row['cvar_20'], 2)}</td>"
        f"<td>{_fmt(row['worst_final_pnl'], 2)}</td>"
        f"<td>{_pct(row['quote_rate'])}</td>"
        f"<td>{_pct(row['fill_rate'])}</td>"
        f"<td>{_pct(row['mean_toxic_fill_rate'])}</td>"
        "</tr>"
        for row in rows
    )


def _backtest_regime_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr><td colspan="6">No backtest regime rows available.</td></tr>'
    return "".join(
        "<tr>"
        f"<td>{escape(row['regime'])}</td>"
        f"<td>{_fmt(row['static_pnl'], 2)}</td>"
        f"<td>{_fmt(row['inventory_pnl'], 2)}</td>"
        f"<td>{_fmt(row['ml_pnl'], 2)}</td>"
        f"<td>{_fmt(row['ml_minus_inventory'], 2)}</td>"
        f"<td>{_pct(row['ml_outperformed_rate'])}</td>"
        "</tr>"
        for row in rows
    )


def _event_rows(rows: list[dict]) -> str:
    if not rows:
        return '<tr><td colspan="7">No event-study rows available.</td></tr>'
    return "".join(
        "<tr>"
        f"<td>{escape(row['event_id'])}</td>"
        f"<td>{escape(row['instrument'])}</td>"
        f"<td>{escape(row['event_date'])}</td>"
        f"<td>{_fmt(row['event_log_return'], 4)}</td>"
        f"<td>{_fmt(row['event_abs_return_zscore'], 3)}</td>"
        f"<td>{_fmt(row['event_vol_5d_zscore'], 3)}</td>"
        f"<td>{'yes' if row['is_event_abs_return_unusual'] or row['is_event_vol_unusual'] else 'no'}</td>"
        "</tr>"
        for row in rows
    )


def _smile_points(points: list[dict]) -> str:
    if not points:
        return ""
    min_strike = min(point["strike"] for point in points)
    max_strike = max(point["strike"] for point in points)
    min_vol = min(point["volatility"] for point in points)
    max_vol = max(point["volatility"] for point in points)
    strike_span = max_strike - min_strike or 1.0
    vol_span = max_vol - min_vol or 1.0
    dots = []
    for point in points:
        left = 8 + ((point["strike"] - min_strike) / strike_span) * 84
        top = 82 - ((point["volatility"] - min_vol) / vol_span) * 66
        dots.append(
            f'<div class="smile-dot" style="left:{left:.1f}%;top:{top:.1f}%">'
            f'<span>{escape(point["label"])}</span>'
            "</div>"
        )
    return "".join(dots)


def _smile_svg(points: list[dict], width: int = 520, height: int = 220) -> str:
    if not points:
        return ""
    min_strike = min(point["strike"] for point in points)
    max_strike = max(point["strike"] for point in points)
    min_vol = min(point["volatility"] for point in points)
    max_vol = max(point["volatility"] for point in points)
    strike_span = max_strike - min_strike or 1.0
    vol_span = max_vol - min_vol or 1.0
    left_pad = 54
    right_pad = 24
    top_pad = 18
    bottom_pad = 42
    plot_width = width - left_pad - right_pad
    plot_height = height - top_pad - bottom_pad
    coords = []
    labels = []
    for point in sorted(points, key=lambda item: item["strike"]):
        x = left_pad + ((point["strike"] - min_strike) / strike_span) * plot_width
        y = top_pad + (1.0 - ((point["volatility"] - min_vol) / vol_span)) * plot_height
        coords.append(f"{x:.1f},{y:.1f}")
        labels.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" class="smile-circle"/>'
            f'<text x="{x:.1f}" y="{height - 18}" class="axis-label" text-anchor="middle">{escape(point["label"])}</text>'
            f'<text x="{x:.1f}" y="{y - 10:.1f}" class="point-label" text-anchor="middle">{_pct(point["volatility"])}</text>'
        )
    return (
        f'<svg class="smile-svg" viewBox="0 0 {width} {height}" role="img" aria-label="FX smile chart">'
        f'<line x1="{left_pad}" y1="{top_pad}" x2="{left_pad}" y2="{height - bottom_pad}" class="axis-line"/>'
        f'<line x1="{left_pad}" y1="{height - bottom_pad}" x2="{width - right_pad}" y2="{height - bottom_pad}" class="axis-line"/>'
        f'<polyline points="{" ".join(coords)}" class="smile-line"/>'
        f'{"".join(labels)}'
        f'<text x="12" y="24" class="axis-label">vol</text>'
        f'<text x="{width - 54}" y="{height - 8}" class="axis-label">strike</text>'
        "</svg>"
    )


def _surface_heatmap(surface: list[list[dict]], width: int = 520, height: int = 260) -> str:
    if not surface:
        return ""
    flat = [cell for row in surface for cell in row]
    min_price = min(cell["price"] for cell in flat)
    max_price = max(cell["price"] for cell in flat)
    span = max_price - min_price or 1.0
    rows = len(surface)
    cols = len(surface[0])
    left_pad = 48
    top_pad = 18
    right_pad = 18
    bottom_pad = 42
    plot_width = width - left_pad - right_pad
    plot_height = height - top_pad - bottom_pad
    cell_width = plot_width / cols
    cell_height = plot_height / rows
    rects = []
    for row_index, row in enumerate(surface):
        for col_index, cell in enumerate(row):
            intensity = (cell["price"] - min_price) / span
            red = int(30 + 20 * intensity)
            green = int(80 + 120 * intensity)
            blue = int(100 + 130 * intensity)
            x = left_pad + col_index * cell_width
            y = top_pad + row_index * cell_height
            rects.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell_width + 0.4:.1f}" height="{cell_height + 0.4:.1f}" '
                f'fill="rgb({red},{green},{blue})"><title>spot {_fmt(cell["spot"], 2)}, vol {_pct(cell["volatility"])}, price {_fmt(cell["price"], 3)}</title></rect>'
            )
    return (
        f'<svg class="research-chart" viewBox="0 0 {width} {height}" role="img" aria-label="Option price surface heatmap">'
        f'<text x="{left_pad}" y="13" class="chart-title">Garman-Kohlhagen price surface</text>'
        f'{"".join(rects)}'
        f'<text x="{left_pad}" y="{height - 12}" class="axis-label">spot increases -></text>'
        f'<text x="10" y="{top_pad + 16}" class="axis-label" transform="rotate(-90 10,{top_pad + 16})">volatility</text>'
        "</svg>"
    )


def _surface_3d(surface: list[list[dict]], width: int = 640, height: int = 360) -> str:
    if not surface:
        return ""
    flat = [cell for row in surface for cell in row]
    min_price = min(cell["price"] for cell in flat)
    max_price = max(cell["price"] for cell in flat)
    span = max_price - min_price or 1.0
    rows = len(surface)
    cols = len(surface[0])
    origin_x = width * 0.50
    origin_y = height * 0.60
    x_step = width * 0.028
    y_step = height * 0.025
    z_scale = height * 0.26

    def project(row_index: int, col_index: int, price: float) -> tuple[float, float]:
        row_center = row_index - (rows - 1) / 2
        col_center = col_index - (cols - 1) / 2
        normalized_price = (price - min_price) / span
        x = origin_x + (col_center - row_center) * x_step
        y = origin_y + (col_center + row_center) * y_step - normalized_price * z_scale
        return x, y

    polygons = []
    for row_index in range(rows - 1):
        for col_index in range(cols - 1):
            cells = [
                surface[row_index][col_index],
                surface[row_index][col_index + 1],
                surface[row_index + 1][col_index + 1],
                surface[row_index + 1][col_index],
            ]
            points = [
                project(row_index, col_index, cells[0]["price"]),
                project(row_index, col_index + 1, cells[1]["price"]),
                project(row_index + 1, col_index + 1, cells[2]["price"]),
                project(row_index + 1, col_index, cells[3]["price"]),
            ]
            avg_price = sum(cell["price"] for cell in cells) / len(cells)
            intensity = (avg_price - min_price) / span
            red = int(28 + 35 * intensity)
            green = int(95 + 125 * intensity)
            blue = int(112 + 105 * intensity)
            opacity = 0.68 + 0.24 * intensity
            point_text = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
            polygons.append(
                f'<polygon points="{point_text}" class="surface-face" '
                f'fill="rgba({red},{green},{blue},{opacity:.2f})">'
                f'<title>spot {_fmt(cells[0]["spot"], 2)} to {_fmt(cells[1]["spot"], 2)}, '
                f'vol {_pct(cells[0]["volatility"])} to {_pct(cells[3]["volatility"])}, '
                f'price {_fmt(avg_price, 3)}</title></polygon>'
            )

    base_left = project(rows - 1, 0, min_price)
    base_right = project(rows - 1, cols - 1, min_price)
    base_back = project(0, cols - 1, min_price)
    peak = project(0, cols - 1, max_price)
    return (
        f'<svg class="surface-3d" viewBox="0 0 {width} {height}" role="img" aria-label="3D option price surface">'
        '<defs>'
        '<linearGradient id="surfaceGlow" x1="0%" x2="100%" y1="0%" y2="100%">'
        '<stop offset="0%" stop-color="#43c6db" stop-opacity="0.28"/>'
        '<stop offset="100%" stop-color="#67d17a" stop-opacity="0.06"/>'
        '</linearGradient>'
        '</defs>'
        f'<rect x="18" y="18" width="{width - 36}" height="{height - 36}" rx="4" class="surface-backdrop"/>'
        f'<text x="34" y="42" class="chart-title">3D GK option price surface</text>'
        f'<line x1="{base_left[0]:.1f}" y1="{base_left[1]:.1f}" x2="{base_right[0]:.1f}" y2="{base_right[1]:.1f}" class="surface-axis"/>'
        f'<line x1="{base_right[0]:.1f}" y1="{base_right[1]:.1f}" x2="{base_back[0]:.1f}" y2="{base_back[1]:.1f}" class="surface-axis"/>'
        f'<line x1="{base_back[0]:.1f}" y1="{base_back[1]:.1f}" x2="{peak[0]:.1f}" y2="{peak[1]:.1f}" class="surface-axis"/>'
        f'{"".join(polygons)}'
        f'<text x="{base_right[0] - 10:.1f}" y="{base_right[1] + 28:.1f}" class="axis-label">spot</text>'
        f'<text x="{base_back[0] + 10:.1f}" y="{base_back[1] + 4:.1f}" class="axis-label">vol</text>'
        f'<text x="{peak[0] + 8:.1f}" y="{peak[1] + 4:.1f}" class="axis-label">price</text>'
        "</svg>"
    )


def _prediction_scatter(points: list[dict], width: int = 520, height: int = 260) -> str:
    if not points:
        return ""
    values = [value for point in points for value in (point["actual"], point["predicted"])]
    low = min(values)
    high = max(values)
    span = high - low or 1.0
    pad = 42
    plot_width = width - 2 * pad
    plot_height = height - 2 * pad

    def project_x(value: float) -> float:
        return pad + ((value - low) / span) * plot_width

    def project_y(value: float) -> float:
        return height - pad - ((value - low) / span) * plot_height

    dots = "".join(
        f'<circle cx="{project_x(point["actual"]):.1f}" cy="{project_y(point["predicted"]):.1f}" r="3" class="scatter-dot"/>'
        for point in points
    )
    return (
        f'<svg class="research-chart" viewBox="0 0 {width} {height}" role="img" aria-label="ML predicted versus fair option price">'
        f'<text x="{pad}" y="16" class="chart-title">ML predicted price vs GK fair price</text>'
        f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{pad}" class="diag-line"/>'
        f'{dots}'
        f'<text x="{width / 2:.1f}" y="{height - 8}" class="axis-label" text-anchor="middle">GK fair price</text>'
        f'<text x="14" y="{height / 2:.1f}" class="axis-label" transform="rotate(-90 14,{height / 2:.1f})">ML predicted price</text>'
        "</svg>"
    )


def _residual_chart(points: list[dict], width: int = 520, height: int = 180) -> str:
    if not points:
        return ""
    sample = points[:70]
    max_abs = max(abs(point["residual"]) for point in sample) or 1.0
    pad = 30
    plot_width = width - 2 * pad
    mid_y = height / 2
    bar_width = plot_width / len(sample)
    bars = []
    for index, point in enumerate(sample):
        x = pad + index * bar_width
        bar_height = abs(point["residual"]) / max_abs * (height / 2 - pad)
        y = mid_y - bar_height if point["residual"] >= 0 else mid_y
        klass = "residual-pos" if point["residual"] >= 0 else "residual-neg"
        bars.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width * 0.75:.1f}" height="{bar_height:.1f}" class="{klass}"/>')
    return (
        f'<svg class="residual-chart" viewBox="0 0 {width} {height}" role="img" aria-label="Option pricing residual chart">'
        f'<text x="{pad}" y="16" class="chart-title">prediction residuals</text>'
        f'<line x1="{pad}" y1="{mid_y:.1f}" x2="{width - pad}" y2="{mid_y:.1f}" class="zero-line"/>'
        f'{"".join(bars)}'
        "</svg>"
    )


def _ml_neuron(ml: dict) -> str:
    inputs = [
        ("flow imbalance", "sequence"),
        ("same-side run", "memory"),
        ("recent vol", "speed"),
        ("spread", "cost"),
        ("inventory", "risk"),
    ]
    input_html = "".join(f'<div class="neuron-input"><span></span>{escape(label)}<small>{escape(tag)}</small></div>' for label, tag in inputs)
    return f"""
      <div class="neuron-panel">
        <div class="neuron-inputs">{input_html}</div>
        <div class="neuron-wires"></div>
        <div class="neuron-big">
          <b>{_fmt(ml["roc_auc"], 3)}</b>
          <span>classifier</span>
        </div>
        <div class="neuron-output">
          <b>quote control</b>
          <span>widen / reduce / stop</span>
        </div>
      </div>
    """


def _network_layers() -> str:
    def layer(label: str, count: int) -> str:
        nodes = "".join('<span class="nn-node"></span>' for _ in range(count))
        return f'<div class="nn-layer"><b>{escape(label)}</b><div>{nodes}</div></div>'

    return (
        '<div class="nn-stack">'
        f'{layer("inputs", 5)}'
        '<div class="nn-link"></div>'
        f'{layer("hidden", 4)}'
        '<div class="nn-link"></div>'
        f'{layer("output", 1)}'
        '</div>'
    )


def _option_ml_panel(option_ml: dict) -> str:
    return f"""
      <section class="full" data-stage="option ml">
        <h2>Option Pricing Via Machine Learning Graphs</h2>
        <div class="metric-grid compact-metrics">
          {_metric("RF RMSE", _fmt(option_ml["rmse"], 4))}
          {_metric("RF MAE", _fmt(option_ml["mae"], 4))}
          {_metric("RF R2", _fmt(option_ml["r2"], 4))}
        </div>
        <div class="research-graphs">
          <div class="chart-card chart-card-wide">{_surface_3d(option_ml["surface"])}</div>
          {_surface_heatmap(option_ml["surface"])}
          {_prediction_scatter(option_ml["scatter"])}
          {_residual_chart(option_ml["residuals"])}
        </div>
      </section>
    """


def render_dashboard_html(data: dict) -> str:
    trading = data["trading"]
    pricing = data["pricing"]
    option_ml = data["option_ml"]
    ml = data["ml"]
    backtest = data.get("backtest", {"strategies": [], "regimes": [], "headline": {}})
    events = data["events"]
    payload = escape(json.dumps(data, default=str))

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{escape(data['title'])}</title>
  <style>
    :root {{
      --bg: #080b0f;
      --panel: #101820;
      --panel-2: #0d1319;
      --grid: #22313d;
      --text: #dce5e8;
      --muted: #7f919a;
      --cyan: #43c6db;
      --green: #67d17a;
      --red: #ec7063;
      --amber: #d8a24a;
      --line: #314451;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      letter-spacing: 0;
    }}
    .shell {{ min-height: 100vh; padding: 18px; }}
    header {{
      display: flex; justify-content: space-between; align-items: flex-end;
      border-bottom: 1px solid var(--line); padding-bottom: 14px; margin-bottom: 14px;
    }}
    h1 {{ margin: 0; font-size: 22px; font-weight: 700; }}
    .subtitle {{ color: var(--muted); font-size: 12px; margin-top: 4px; }}
    .status {{ display: flex; gap: 10px; align-items: center; font-size: 12px; color: var(--muted); }}
    .pulse {{ width: 8px; height: 8px; background: var(--green); border-radius: 50%; box-shadow: 0 0 12px var(--green); }}
    .grid {{ display: grid; grid-template-columns: 1.25fr 0.9fr 1fr; gap: 12px; }}
    section {{
      background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
      padding: 12px; min-width: 0;
    }}
    h2 {{ margin: 0 0 10px; font-size: 13px; color: #f0f6f7; font-weight: 700; text-transform: uppercase; }}
    .metric-grid {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }}
    .metric {{ background: var(--panel-2); border: 1px solid var(--grid); border-radius: 4px; padding: 9px; }}
    .metric span {{ display: block; color: var(--muted); font-size: 11px; margin-bottom: 5px; }}
    .metric strong {{ font-size: 18px; color: var(--text); font-variant-numeric: tabular-nums; }}
    .wire-flow {{
      display: grid; grid-template-columns: 1fr 34px 1fr 34px 1fr 34px 1fr 34px 1fr 34px 1fr;
      gap: 0; align-items: center; min-height: 130px;
    }}
    .flow-node, .neuron-node {{
      min-height: 96px; border: 1px solid var(--grid); border-radius: 6px; background: var(--panel-2);
      padding: 10px; display: flex; flex-direction: column; justify-content: center; gap: 6px;
    }}
    .flow-node span {{
      width: 22px; height: 22px; border: 1px solid var(--cyan); color: var(--cyan);
      display: inline-flex; align-items: center; justify-content: center; font-size: 11px;
    }}
    .flow-node b, .neuron-node b {{ font-size: 13px; }}
    .flow-node small, .neuron-node small {{ color: var(--muted); font-size: 11px; line-height: 1.35; }}
    .wire {{ height: 2px; background: linear-gradient(90deg, var(--cyan), var(--green)); position: relative; }}
    .wire::after {{ content: ""; position: absolute; right: -1px; top: -4px; width: 10px; height: 10px; border-top: 2px solid var(--green); border-right: 2px solid var(--green); transform: rotate(45deg); }}
    .neuron-node {{ align-items: center; text-align: center; border-color: rgba(67, 198, 219, 0.7); }}
    .neuron-core {{
      width: 46px; height: 46px; border-radius: 50%; border: 2px solid var(--cyan);
      display: flex; align-items: center; justify-content: center; color: var(--cyan);
      box-shadow: 0 0 20px rgba(67, 198, 219, 0.22);
    }}
    .calc-flow {{ display: grid; grid-template-columns: repeat(7, minmax(0, 1fr)); gap: 7px; margin-bottom: 10px; }}
    .calc-step {{ background: var(--panel-2); border: 1px solid var(--grid); padding: 8px; min-height: 58px; display: flex; flex-direction: column; justify-content: space-between; }}
    .calc-step span {{ color: var(--muted); font-size: 10px; text-transform: uppercase; }}
    .calc-step b {{ font-size: 15px; font-variant-numeric: tabular-nums; }}
    .line-chart {{ width: 100%; height: 136px; margin-top: 12px; background: #091016; border: 1px solid var(--grid); }}
    .zero-line {{ stroke: #314451; stroke-width: 1; }}
    .pnl-line {{ fill: none; stroke: var(--green); stroke-width: 2.5; }}
    .book {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .depth-title {{ color: var(--muted); font-size: 11px; margin-bottom: 6px; }}
    .depth-row {{ display: grid; grid-template-columns: 82px 1fr 42px; gap: 7px; align-items: center; height: 34px; font-size: 13px; }}
    .depth-bar {{ height: 20px; background: #0a1117; border: 1px solid var(--grid); }}
    .depth-bar i {{ display: block; height: 100%; }}
    .bid .depth-bar i {{ background: rgba(103, 209, 122, 0.65); }}
    .ask .depth-bar i {{ background: rgba(236, 112, 99, 0.65); }}
    .own span:first-child {{ color: var(--cyan); }}
    .smile-box {{ position: relative; height: 170px; border: 1px solid var(--grid); background: #091016; margin-top: 8px; }}
    .smile-dot {{ position: absolute; transform: translate(-50%, -50%); width: 10px; height: 10px; background: var(--cyan); border-radius: 50%; }}
    .smile-dot span {{ position: absolute; top: 13px; left: -24px; width: 70px; color: var(--muted); font-size: 10px; text-align: center; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th, td {{ text-align: right; border-bottom: 1px solid var(--grid); padding: 7px 6px; font-variant-numeric: tabular-nums; }}
    th:first-child, td:first-child {{ text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; }}
    .wide {{ grid-column: span 2; }}
    .full {{ grid-column: 1 / -1; }}
    .thresholds {{ display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: 8px; margin-top: 10px; }}
    .threshold {{ border: 1px solid var(--grid); border-radius: 4px; padding: 8px; background: var(--panel-2); }}
    .threshold b {{ color: var(--amber); }}
    .threshold span {{ display: block; color: var(--muted); font-size: 11px; margin-top: 5px; }}
    .smile-svg {{ width: 100%; height: 240px; background: #091016; border: 1px solid var(--grid); }}
    .axis-line {{ stroke: var(--grid); stroke-width: 1; }}
    .smile-line {{ fill: none; stroke: var(--cyan); stroke-width: 2.5; }}
    .smile-circle {{ fill: var(--cyan); stroke: #dce5e8; stroke-width: 1; }}
    .axis-label, .point-label {{ fill: var(--muted); font-size: 11px; }}
    .point-label {{ fill: var(--text); }}
    .neuron-panel {{ display: grid; grid-template-columns: 1.1fr 90px 160px 1fr; align-items: center; gap: 12px; margin-top: 12px; }}
    .neuron-inputs {{ display: grid; gap: 7px; }}
    .neuron-input {{ display: grid; grid-template-columns: 14px 1fr auto; gap: 8px; align-items: center; color: var(--text); font-size: 12px; }}
    .neuron-input span {{ width: 10px; height: 10px; background: var(--amber); border-radius: 50%; box-shadow: 0 0 10px rgba(216, 162, 74, 0.4); }}
    .neuron-input small {{ color: var(--muted); font-size: 10px; }}
    .neuron-wires {{ height: 92px; background: linear-gradient(90deg, transparent, rgba(67,198,219,0.35), transparent); border-top: 1px solid var(--grid); border-bottom: 1px solid var(--grid); }}
    .neuron-big {{ width: 132px; height: 132px; border-radius: 50%; border: 2px solid var(--cyan); display: flex; flex-direction: column; align-items: center; justify-content: center; box-shadow: 0 0 28px rgba(67, 198, 219, 0.22); }}
    .neuron-big b {{ font-size: 28px; color: var(--cyan); }}
    .neuron-big span, .neuron-output span {{ color: var(--muted); font-size: 11px; }}
    .neuron-output {{ border: 1px solid var(--grid); background: var(--panel-2); padding: 14px; border-radius: 6px; }}
    .neuron-output b {{ display: block; margin-bottom: 6px; }}
    .research-graphs {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; margin-top: 12px; }}
    .chart-card {{ min-width: 0; }}
    .chart-card-wide {{ grid-column: span 3; }}
    .research-chart, .residual-chart, .surface-3d {{ width: 100%; background: #091016; border: 1px solid var(--grid); }}
    .surface-backdrop {{ fill: url(#surfaceGlow); stroke: var(--grid); }}
    .surface-axis {{ stroke: rgba(220, 229, 232, 0.42); stroke-width: 1.2; }}
    .surface-face {{ stroke: rgba(8, 11, 15, 0.58); stroke-width: 0.7; }}
    .chart-title {{ fill: var(--text); font-size: 12px; font-weight: 700; }}
    .diag-line {{ stroke: var(--amber); stroke-width: 1.5; stroke-dasharray: 5 4; }}
    .scatter-dot {{ fill: rgba(67,198,219,0.68); }}
    .residual-pos {{ fill: rgba(103, 209, 122, 0.72); }}
    .residual-neg {{ fill: rgba(236, 112, 99, 0.72); }}
    .compact-metrics {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
    .nn-stack {{ display: grid; grid-template-columns: 1fr 44px 1fr 44px 1fr; align-items: center; gap: 8px; margin-top: 12px; }}
    .nn-layer {{ border: 1px solid var(--grid); background: var(--panel-2); border-radius: 6px; padding: 10px; text-align: center; }}
    .nn-layer b {{ display: block; font-size: 11px; color: var(--muted); margin-bottom: 8px; }}
    .nn-layer div {{ display: flex; justify-content: center; gap: 7px; flex-wrap: wrap; }}
    .nn-node {{ width: 16px; height: 16px; border-radius: 50%; background: var(--cyan); box-shadow: 0 0 12px rgba(67, 198, 219, 0.35); }}
    .nn-link {{ height: 2px; background: linear-gradient(90deg, var(--cyan), var(--amber)); }}
    .muted {{ color: var(--muted); }}
    .build-strip {{ display: grid; grid-template-columns: 160px 1fr; gap: 10px; align-items: center; margin-bottom: 12px; }}
    .build-label {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
    .build-track {{ height: 8px; background: #071016; border: 1px solid var(--grid); border-radius: 999px; overflow: hidden; }}
    .build-bar {{ width: 0%; height: 100%; background: linear-gradient(90deg, var(--cyan), var(--green), var(--amber)); transition: width 360ms ease; }}
    section[data-stage] {{ opacity: 0.22; transform: translateY(8px); filter: saturate(0.65); transition: opacity 520ms ease, transform 520ms ease, filter 520ms ease, border-color 520ms ease; }}
    section[data-stage].is-built {{ opacity: 1; transform: translateY(0); filter: saturate(1); border-color: rgba(67, 198, 219, 0.38); }}
    body.is-processing .wire {{ background-size: 220% 100%; animation: wireFlow 900ms linear infinite; }}
    body.is-processing .pulse {{ animation: pulseGlow 800ms ease-in-out infinite alternate; }}
    .surface-face, .scatter-dot, .residual-pos, .residual-neg, .smile-circle {{ opacity: 0; }}
    section.is-built .surface-face {{ animation: riseSurface 720ms ease forwards; }}
    section.is-built .scatter-dot {{ animation: popPoint 420ms ease forwards; }}
    section.is-built .residual-pos, section.is-built .residual-neg {{ animation: growBar 520ms ease forwards; transform-box: fill-box; transform-origin: center bottom; }}
    section.is-built .smile-circle {{ animation: popPoint 420ms ease forwards; }}
    section.is-built .pnl-line, section.is-built .smile-line {{ stroke-dasharray: 900; stroke-dashoffset: 900; animation: drawLine 1100ms ease forwards; }}
    @keyframes wireFlow {{ from {{ background-position: 0 0; }} to {{ background-position: 220% 0; }} }}
    @keyframes pulseGlow {{ from {{ box-shadow: 0 0 8px var(--green); }} to {{ box-shadow: 0 0 22px var(--green); }} }}
    @keyframes drawLine {{ to {{ stroke-dashoffset: 0; }} }}
    @keyframes popPoint {{ from {{ opacity: 0; transform: scale(0.4); }} to {{ opacity: 1; transform: scale(1); }} }}
    @keyframes growBar {{ from {{ opacity: 0; transform: scaleY(0.08); }} to {{ opacity: 1; transform: scaleY(1); }} }}
    @keyframes riseSurface {{ from {{ opacity: 0; transform: translateY(10px); }} to {{ opacity: 1; transform: translateY(0); }} }}
    @media (max-width: 1100px) {{ .grid {{ grid-template-columns: 1fr; }} .wide {{ grid-column: auto; }} .wire-flow {{ grid-template-columns: 1fr; gap: 8px; }} .wire {{ height: 24px; width: 2px; margin: 0 auto; }} .neuron-panel, .research-graphs {{ grid-template-columns: 1fr; }} .chart-card-wide {{ grid-column: auto; }} }}
    @media (max-width: 720px) {{ .metric-grid, .thresholds, .book, .calc-flow {{ grid-template-columns: 1fr; }} header {{ align-items: flex-start; flex-direction: column; gap: 8px; }} }}
  </style>
</head>
<body>
  <div class="shell">
    <header>
      <div>
        <h1>{escape(data['title'])}</h1>
        <div class="subtitle">Pricing, microstructure, ML adverse selection, and World Cup FX stress testing</div>
      </div>
      <div class="status"><span class="pulse"></span><span id="build-status">reading local research payload</span></div>
    </header>
    <div class="build-strip" aria-label="Dashboard processing progress">
      <div class="build-label">processing data</div>
      <div class="build-track"><div class="build-bar" id="build-bar"></div></div>
    </div>

    <main class="grid">
      <section class="full" data-stage="signal flow">
        <h2>System Signal Flow</h2>
        {_flow_diagram(pricing, ml, trading)}
      </section>

      <section class="wide" data-stage="pnl and inventory">
        <h2>Live PnL And Inventory</h2>
        <div class="metric-grid">
          {_metric("Live PnL", _fmt(trading["final_pnl"]))}
          {_metric("Inventory", _fmt(trading["final_position"], 0))}
          {_metric("Cash", _fmt(trading["final_cash"]))}
          {_metric("Best Bid", _fmt(trading["best_bid"], 4))}
          {_metric("Best Ask", _fmt(trading["best_ask"], 4))}
          {_metric("Spread", _fmt(trading["spread"], 4))}
        </div>
        {_polyline(trading["pnl_path"])}
      </section>

      <section data-stage="order book">
        <h2>Order Book Visual</h2>
        <div class="book">
          <div><div class="depth-title">Bids</div>{_depth_rows(trading["bids"], "bid")}</div>
          <div><div class="depth-title">Asks</div>{_depth_rows(trading["asks"], "ask")}</div>
        </div>
      </section>

      <section data-stage="option pricing">
        <h2>Option Pricing Steps</h2>
        <div class="calc-flow">{_pricing_steps(pricing)}</div>
        <div class="metric-grid">
          {_metric("Price", _fmt(pricing["option_price"], 4))}
          {_metric("Delta", _fmt(pricing["delta"], 4))}
          {_metric("Gamma", _fmt(pricing["gamma"], 4))}
          {_metric("Vega", _fmt(pricing["vega"], 4))}
          {_metric("Theta", _fmt(pricing["theta"], 4))}
          {_metric("Vanna", _fmt(pricing["vanna"], 4))}
        </div>
      </section>

      <section data-stage="vol smile">
        <h2>25D FX Smile Visual</h2>
        {_smile_svg(pricing["smile"])}
      </section>

      {_option_ml_panel(option_ml)}

      <section class="wide" data-stage="ml classifier">
        <h2>ML Toxic-Flow Classifier Neuron</h2>
        <div class="metric-grid">
          {_metric("Accuracy", _pct(ml["accuracy"]))}
          {_metric("Precision", _pct(ml["precision"]))}
          {_metric("Recall", _pct(ml["recall"]))}
          {_metric("ROC-AUC", _fmt(ml["roc_auc"], 3))}
          {_metric("Brier", _fmt(ml["brier_score"], 3))}
          {_metric("Event Flags", str(events["unusual_count"]))}
        </div>
        <div class="thresholds">
          {"".join(f'<div class="threshold"><b>{_fmt(row["threshold"], 2)}</b><span>precision {_pct(row["precision"])}</span><span>recall {_pct(row["recall"])}</span><span>fp {_pct(row["false_positive_rate"])}</span></div>' for row in ml["thresholds"])}
        </div>
        {_ml_neuron(ml)}
        {_network_layers()}
      </section>

      <section class="full" data-stage="regime robustness">
        <h2>Regime Robustness</h2>
        <table>
          <thead><tr><th>regime</th><th>baseline pnl</th><th>model pnl</th><th>diff</th><th>outperform</th><th>model quotes</th><th>toxic p</th></tr></thead>
          <tbody>{_regime_rows(ml["regimes"])}</tbody>
        </table>
      </section>

      <section class="full" data-stage="backtest report">
        <h2>Backtest And Risk Report</h2>
        <div class="metric-grid">
          {_metric("Best Strategy", str(backtest.get("headline", {}).get("best_strategy", "n/a")))}
          {_metric("Best Mean PnL", _fmt(backtest.get("headline", {}).get("best_mean_pnl")))}
          {_metric("ML - Inventory", _fmt(backtest.get("headline", {}).get("ml_minus_inventory")))}
        </div>
        <table>
          <thead><tr><th>strategy</th><th>mean pnl</th><th>CVaR20</th><th>worst pnl</th><th>quote rate</th><th>fill rate</th><th>toxic fills</th></tr></thead>
          <tbody>{_backtest_strategy_rows(backtest.get("strategies", []))}</tbody>
        </table>
        <table>
          <thead><tr><th>regime</th><th>static</th><th>inventory</th><th>ML</th><th>ML - inv</th><th>outperform</th></tr></thead>
          <tbody>{_backtest_regime_rows(backtest.get("regimes", []))}</tbody>
        </table>
      </section>

      <section class="full" data-stage="event stress">
        <h2>World Cup FX Event Study</h2>
        <table>
          <thead><tr><th>event</th><th>instrument</th><th>date</th><th>return</th><th>abs z</th><th>vol z</th><th>unusual</th></tr></thead>
          <tbody>{_event_rows(events["rows"])}</tbody>
        </table>
      </section>
    </main>
  </div>
  <script type="application/json" id="dashboard-data">{payload}</script>
  <script>
    const payloadNode = document.getElementById("dashboard-data");
    const dashboardData = JSON.parse(payloadNode.textContent);
    const statusNode = document.getElementById("build-status");
    const progressNode = document.getElementById("build-bar");
    const stages = Array.from(document.querySelectorAll("section[data-stage]"));
    document.body.classList.add("is-processing");

    function describeStage(stageName) {{
      const labels = {{
        "signal flow": "linking option inputs, fair value, book, ML, and PnL",
        "pnl and inventory": `simulating live path: final PnL ${{dashboardData.trading.final_pnl.toFixed(2)}}`,
        "order book": "building bid/ask depth with price-time priority state",
        "option pricing": `pricing GK call at vol ${{(dashboardData.pricing.inputs.volatility * 100).toFixed(1)}}%`,
        "vol smile": "fitting 25D put, ATM, and 25D call smile points",
        "option ml": `training option-pricing RF: R2 ${{dashboardData.option_ml.r2.toFixed(3)}}`,
        "ml classifier": `scoring toxic-flow classifier: ROC-AUC ${{dashboardData.ml.roc_auc.toFixed(3)}}`,
        "regime robustness": "aggregating baseline vs model-aware market-making regimes",
        "backtest report": "comparing static, inventory-aware, and ML-aware risk metrics",
        "event stress": `loading World Cup FX event rows: ${{dashboardData.events.rows.length}}`
      }};
      return labels[stageName] || `building ${{stageName}}`;
    }}

    stages.forEach((stage, index) => {{
      window.setTimeout(() => {{
        const stageName = stage.dataset.stage;
        stage.classList.add("is-built");
        statusNode.textContent = describeStage(stageName);
        progressNode.style.width = `${{Math.round(((index + 1) / stages.length) * 100)}}%`;
        if (index === stages.length - 1) {{
          window.setTimeout(() => {{
            statusNode.textContent = "research dashboard built from local data";
            document.body.classList.remove("is-processing");
          }}, 650);
        }}
      }}, 260 + index * 470);
    }});
  </script>
</body>
</html>"""
