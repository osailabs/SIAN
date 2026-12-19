"""Generate publication-grade SVG figures and an interactive HTML summary from ablation_results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _svg_pareto_chart(models: dict[str, Any]) -> str:
    """SVG scatter + bar Pareto chart: Rust CPU Incremental Latency (ms) vs Unseen-Theme Metrics."""
    order = ["a0_small", "a2_monarch", "a1_gated", "a0_deep", "a3_vit_5l", "a3_vit_12l"]
    labels = {
        "a0_small": "A0 Pure SIAN (12L)",
        "a2_monarch": "A2 Monarch SIAN (12L)",
        "a1_gated": "A1 Gated SIAN (12L)",
        "a0_deep": "A0-Deep SIAN (24L)",
        "a3_vit_5l": "A3 ViT-Tiny (5L)",
        "a3_vit_12l": "A3 ViT-Tiny (12L)",
    }
    colors = {
        "a0_small": "#2563eb",
        "a2_monarch": "#059669",
        "a1_gated": "#7c3aed",
        "a0_deep": "#0891b2",
        "a3_vit_5l": "#d97706",
        "a3_vit_12l": "#dc2626",
    }

    pts = []
    for k in order:
        if k not in models or not models[k].get("runtime"):
            continue
        m = models[k]
        lat = m["runtime"]["cpu_bench"]["incr10_full_p50_ms"]
        ft = m["eval"]["finetuned"]
        avg_score = 100.0 * (ft["h1_flag_macro_f1"] + ft["h2_verify_acc"] + ft["h3_cand_top1"]) / 3.0
        size_mb = m["runtime"]["int8_mb"]
        pts.append((k, labels[k], colors[k], lat, avg_score, size_mb, ft["h1_flag_macro_f1"] * 100, ft["h2_verify_acc"] * 100, ft["h3_cand_top1"] * 100))

    if not pts:
        return "<svg xmlns='http://www.w3.org/2000/svg' width='600' height='200'><text x='20' y='100'>No runtime data</text></svg>"

    W, H = 760, 420
    pad_l, pad_r, pad_t, pad_b = 76, 40, 48, 66
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b

    max_x = max(p[3] for p in pts) * 1.15
    min_y = max(0.0, min(p[4] for p in pts) - 6.0)
    max_y = min(100.0, max(p[4] for p in pts) + 4.0)
    if max_y - min_y < 10.0:
        min_y = max(0.0, max_y - 12.0)

    def sx(v: float) -> float:
        return pad_l + (v / max_x) * pw

    def sy(v: float) -> float:
        return pad_t + ph - ((v - min_y) / max(max_y - min_y, 1e-6)) * ph

    lines = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{W}' height='{H}' viewBox='0 0 {W} {H}' style='font-family:Inter,Segoe UI,Arial,sans-serif;background:#ffffff'>",
        f"<text x='{W/2:.0f}' y='26' text-anchor='middle' font-size='15' font-weight='700' fill='#0f172a'>SIAN A0-A3 Pareto Frontier: Native Rust CPU Latency vs. Unseen-Theme Score</text>",
        f"<rect x='{pad_l}' y='{pad_t}' width='{pw}' height='{ph}' fill='#f8fafc' stroke='#cbd5e1'/>",
    ]

    # Grid lines
    for i in range(5):
        yv = min_y + (max_y - min_y) * i / 4.0
        yy = sy(yv)
        lines.append(f"<line x1='{pad_l}' y1='{yy:.1f}' x2='{pad_l+pw}' y2='{yy:.1f}' stroke='#e2e8f0' stroke-dasharray='4,4'/>")
        lines.append(f"<text x='{pad_l-10}' y='{yy+4:.1f}' text-anchor='end' font-size='11' fill='#475569'>{yv:.1f}%</text>")
    for i in range(6):
        xv = max_x * i / 5.0
        xx = sx(xv)
        lines.append(f"<line x1='{xx:.1f}' y1='{pad_t}' x2='{xx:.1f}' y2='{pad_t+ph}' stroke='#e2e8f0' stroke-dasharray='4,4'/>")
        lines.append(f"<text x='{xx:.1f}' y='{pad_t+ph+20}' text-anchor='middle' font-size='11' fill='#475569'>{xv:.0f} ms</text>")

    lines.append(f"<text x='{pad_l + pw/2:.0f}' y='{H-16}' text-anchor='middle' font-size='12' font-weight='600' fill='#334155'>Native Rust sian-rt CPU p50 Latency — 10% Dirty Incremental Frame (ms, lower is faster)</text>")
    lines.append(f"<text x='20' y='{pad_t + ph/2:.0f}' text-anchor='middle' font-size='12' font-weight='600' fill='#334155' transform='rotate(-90 20 {pad_t + ph/2:.0f})'>Mean Unseen-Theme Score (H1 F1, H2 Acc, H3 Top-1)</text>")

    for k, lbl, col, lat, score, mb, h1, h2, h3 in pts:
        cx, cy = sx(lat), sy(score)
        r = 6.0 + mb * 1.4
        lines.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r:.1f}' fill='{col}' fill-opacity='0.82' stroke='#0f172a' stroke-width='1.2'/>")
        dx = -10 if cx > pad_l + pw * 0.72 else 12
        anchor = "end" if dx < 0 else "start"
        lines.append(f"<text x='{cx+dx:.1f}' y='{cy-4:.1f}' text-anchor='{anchor}' font-size='11' font-weight='600' fill='#0f172a'>{lbl}</text>")
        lines.append(f"<text x='{cx+dx:.1f}' y='{cy+10:.1f}' text-anchor='{anchor}' font-size='10' fill='#475569'>{lat:.1f}ms | {mb:.2f}MB | {score:.1f}%</text>")

    lines.append("</svg>")
    return "\n".join(lines)


def build_html_dashboard(results: dict[str, Any], out_html: Path, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pareto_svg = _svg_pareto_chart(results["models"])
    (fig_dir / "fig1_pareto_latency_accuracy.svg").write_text(pareto_svg, encoding="utf-8")

    rows = []
    for name, m in results["models"].items():
        ssl = m["ssl"]
        frz = m["eval"]["frozen_probe"]
        ft = m["eval"]["finetuned"]
        rt = m.get("runtime", {})
        cb = rt.get("cpu_bench", {})
        rows.append(
            f"<tr>"
            f"<td><b>{name}</b></td>"
            f"<td>{m['params']['total']/1e6:.2f}M</td>"
            f"<td>{rt.get('int8_mb', 0):.2f} MB</td>"
            f"<td>{ssl['ssl_effective_rank']:.1f}</td>"
            f"<td>{frz['h1_flag_macro_f1']*100:.1f}%</td>"
            f"<td>{ft['h1_flag_macro_f1']*100:.1f}%</td>"
            f"<td>{ft['h1_safety_blocker_f1']*100:.1f}%</td>"
            f"<td>{ft['h2_verify_acc']*100:.1f}%</td>"
            f"<td>{ft['h3_cand_top1']*100:.1f}%</td>"
            f"<td>{ft['h3_icon_only_top1']*100:.1f}%</td>"
            f"<td>{cb.get('cold_full_p50_ms', 0):.1f} ms</td>"
            f"<td>{cb.get('incr10_full_p50_ms', 0):.1f} ms</td>"
            f"<td>{cb.get('incr10_fast_p50_ms', 0):.1f} ms</td>"
            f"</tr>"
        )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>SIAN A0-A3 Controlled Ablation Results</title>
<style>
  body {{ font-family: Inter, Segoe UI, system-ui, sans-serif; margin: 24px; background: #f8fafc; color: #0f172a; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  h1 {{ margin: 0 0 6px 0; font-size: 20px; }}
  .sub {{ color: #475569; font-size: 13px; margin-bottom: 16px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #e2e8f0; text-align: right; }}
  th:first-child, td:first-child {{ text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
  .chart {{ display: flex; justify-content: center; }}
</style>
</head>
<body>
  <div class="card">
    <h1>SIAN — Simple Image Attention Network: Controlled A0–A3 Ablation</h1>
    <div class="sub">GPU: {results['hardware']['gpu_name']} ({results['hardware']['torch_version']}) · Unseen-theme pure-pixel eval (dom_meta=None, masked icon roles) · Native Rust sian-rt CPU latency</div>
    <div class="chart">{pareto_svg}</div>
  </div>
  <div class="card">
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Params</th><th>INT8</th><th>Eff.Rank</th>
          <th>Frozen H1</th><th>FT H1 F1</th><th>Safety F1</th>
          <th>H2 Verify</th><th>H3 Top-1</th><th>H3 Icons</th>
          <th>CPU Cold</th><th>CPU Incr 10%</th><th>CPU Fast Exit</th>
        </tr>
      </thead>
      <tbody>
        {"".join(rows)}
      </tbody>
    </table>
  </div>
</body>
</html>
"""
    out_html.write_text(html, encoding="utf-8")


def main() -> None:
    report_path = ROOT / "runs" / "ablation_v1" / "ablation_results.json"
    results = json.loads(report_path.read_text(encoding="utf-8"))
    build_html_dashboard(
        results,
        out_html=ROOT / "runs" / "ablation_v1" / "ablation_dashboard.html",
        fig_dir=ROOT / "paper" / "figures",
    )
    print("Generated SVG figure and HTML dashboard.")


if __name__ == "__main__":
    main()
