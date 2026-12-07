"""Expert Iteration（強化学習）の世代別成長ダッシュボード HTML 生成器。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def export_training_dashboard(
    history: list[dict[str, Any]],
    output_path: str | Path,
) -> Path:
    """世代ごとの勝率・到達フロア・Val Loss・昇格履歴を閲覧できる HTML ダッシュボードを生成する。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hist_json = json.dumps(history, ensure_ascii=False).replace("</", "<\\/")

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Spire Oracle 強化学習ダッシュボード</title>
<style>
  :root {{
    --bg: #0f172a; --panel: #1e293b; --border: #334155;
    --text: #e2e8f0; --muted: #94a3b8;
    --accent: #f97316; --good: #22c55e; --info: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Yu Gothic UI", system-ui, sans-serif;
  }}
  .wrap {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ margin: 0 0 16px; font-size: 1.5rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 14px; margin-bottom: 16px; }}
  .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }}
  .title {{ font-size: 0.9rem; color: var(--muted); margin-bottom: 8px; }}
  svg {{ width: 100%; height: 170px; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid #263348; }}
  th {{ color: var(--muted); }}
  .promoted {{ color: var(--good); font-weight: 700; }}
  .kept {{ color: var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Spire Oracle Expert Iteration 成長ダッシュボード</h1>
  <div class="grid">
    <div class="card">
      <div class="title">アリーナ勝率推移（オレンジ: A0 / 水色: A20H）</div>
      <svg id="winChart" viewBox="0 0 460 170"></svg>
    </div>
    <div class="card">
      <div class="title">平均到達フロア推移（オレンジ: A0 / 水色: A20H）</div>
      <svg id="floorChart" viewBox="0 0 460 170"></svg>
    </div>
  </div>
  <div class="card">
    <div class="title">世代別ログ</div>
    <table>
      <thead>
        <tr>
          <th>世代</th><th>バッファ規模</th><th>Val Loss</th><th>Floor MAE</th>
          <th>A0 勝率</th><th>A0 平均F</th><th>A20H 勝率</th><th>A20H 平均F</th>
          <th>総合スコア</th><th>昇格</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </div>
</div>
<script>
const HIST = {hist_json};

function drawChart(svgId, seriesA, seriesB, maxY, unit) {{
  const svg = document.getElementById(svgId);
  const w = 460, h = 170, pl = 40, pr = 16, pt = 14, pb = 24;
  const pw = w - pl - pr, ph = h - pt - pb;
  const n = Math.max(HIST.length, 1);
  const sx = i => pl + (n === 1 ? pw / 2 : (i / (n - 1)) * pw);
  const sy = v => pt + ph - (Math.min(Math.max(v, 0), maxY) / maxY) * ph;

  const poly = arr => arr.map((v, i) => `${{sx(i).toFixed(1)}},${{sy(v).toFixed(1)}}`).join(" ");
  let inner = `<line x1="${{pl}}" y1="${{pt}}" x2="${{pl}}" y2="${{pt+ph}}" stroke="#475569"/>`
    + `<line x1="${{pl}}" y1="${{pt+ph}}" x2="${{w-pr}}" y2="${{pt+ph}}" stroke="#475569"/>`
    + `<text x="4" y="${{pt+8}}" fill="#94a3b8" font-size="10">${{maxY}}${{unit}}</text>`
    + `<text x="12" y="${{pt+ph}}" fill="#94a3b8" font-size="10">0</text>`;
  if (seriesA.length > 0) {{
    inner += `<polyline fill="none" stroke="#f97316" stroke-width="2.5" points="${{poly(seriesA)}}"/>`;
    seriesA.forEach((v, i) => {{ inner += `<circle cx="${{sx(i)}}" cy="${{sy(v)}}" r="3.5" fill="#f97316"/>`; }});
  }}
  if (seriesB.length > 0) {{
    inner += `<polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${{poly(seriesB)}}"/>`;
    seriesB.forEach((v, i) => {{ inner += `<circle cx="${{sx(i)}}" cy="${{sy(v)}}" r="3.5" fill="#38bdf8"/>`; }});
  }}
  svg.innerHTML = inner;
}}

drawChart("winChart", HIST.map(x => (x.arena?.a0_win_rate ?? 0) * 100), HIST.map(x => (x.arena?.a20_win_rate ?? 0) * 100), 100, "%");
drawChart("floorChart", HIST.map(x => x.arena?.a0_avg_floor ?? 0), HIST.map(x => x.arena?.a20_avg_floor ?? 0), 56, "F");

document.getElementById("rows").innerHTML = HIST.map(x => `
  <tr>
    <td>Gen ${{x.iteration}}</td>
    <td>${{(x.buffer?.total_samples ?? 0).toLocaleString()}} (${{x.buffer?.unique_runs ?? 0}} runs)</td>
    <td>${{(x.train?.val_loss ?? 0).toFixed(4)}}</td>
    <td>${{(x.train?.val_floor_mae ?? 0).toFixed(1)}}F</td>
    <td>${{((x.arena?.a0_win_rate ?? 0) * 100).toFixed(1)}}%</td>
    <td>${{(x.arena?.a0_avg_floor ?? 0).toFixed(1)}}F</td>
    <td>${{((x.arena?.a20_win_rate ?? 0) * 100).toFixed(1)}}%</td>
    <td>${{(x.arena?.a20_avg_floor ?? 0).toFixed(1)}}F</td>
    <td><strong>${{(x.arena?.score ?? 0).toFixed(2)}}</strong></td>
    <td class="${{x.promoted ? 'promoted' : 'kept'}}">${{x.promoted ? 'PROMOTED' : 'kept'}}</td>
  </tr>
`).join("");
</script>
</body>
</html>
"""
    out.write_text(doc, encoding="utf-8")
    return out
