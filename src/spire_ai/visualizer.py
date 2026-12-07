"""思考可視化モジュール（JSON 保存・コンソール解説・インタラクティブ HTML レポート生成）。"""

from __future__ import annotations

from dataclasses import asdict
import html
import json
from pathlib import Path

from spire_ai.agent import DecisionRecord, RunSummary


def save_trace_json(summary: RunSummary, output_path: Path) -> Path:
    """ランサマリーと全思考トレースを JSON として保存する。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(summary)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path


def format_console_highlights(summary: RunSummary, max_items: int = 12) -> str:
    """ラン内の重要な判断（カードピック・ボスレリック・戦闘の分岐点）をコンソール向けに整形する。"""
    lines = [
        f"=== 思考ハイライト (Seed={summary.seed}, A{summary.ascension}, {summary.outcome}, Act {summary.act} F{summary.floor_num}) ===",
        f"最終HP: {summary.final_hp}/{summary.max_hp} | デッキ: {summary.deck_size}枚 | レリック: {summary.relic_count}個 | 鍵: {summary.keys} | 所要時間: {summary.elapsed_sec:.2f}s",
    ]
    interesting: list[DecisionRecord] = []
    for rec in summary.trace:
        if len(rec.candidates) <= 1:
            continue
        if rec.phase in ("REWARDS", "BOSS_RELIC_REWARDS", "REST_ROOM", "MAP_SCREEN"):
            interesting.append(rec)
        elif rec.phase == "BATTLE":
            # 候補が複数あり、1位と2位で差が出た戦闘判断をピックアップ
            c0, c1 = rec.candidates[0], rec.candidates[1]
            if abs(c0["score"] - c1["score"]) >= 8.0:
                interesting.append(rec)

    step = max(1, len(interesting) // max_items) if len(interesting) > max_items else 1
    sampled = interesting[::step][:max_items]

    for rec in sampled:
        tag = f"BATTLE T{rec.turn}" if rec.phase == "BATTLE" else rec.phase
        lines.append(
            f"\n[Step {rec.step:03d} | F{rec.floor_num:02d} HP {rec.cur_hp}/{rec.max_hp} | {tag}] "
            f"選択: {rec.chosen_label}"
        )
        lines.append(f"  理由: {rec.reason}")
        for rank, c in enumerate(rec.candidates[:3], start=1):
            if rec.phase == "BATTLE":
                pv = " -> ".join(c.get("pv", [])[:4])
                lines.append(
                    f"   #{rank} {c['label']} | score={c['score']} | 期待HP={c['expected_hp']} "
                    f"| 勝率={c['win_rate']*100:.0f}% | 読み筋: {pv}"
                )
            else:
                lines.append(f"   #{rank} {c['label']} | score={c['score']} | {c.get('reason', '')}")

    return "\n".join(lines)


def _build_hp_svg(trace: list[DecisionRecord], max_hp: int) -> str:
    """フロアごとの HP 推移 SVG チャートを生成する。"""
    if not trace:
        return ""

    # フロアごとの最終 HP を抽出
    floor_hp: dict[int, tuple[int, int]] = {}
    for rec in trace:
        floor_hp[rec.floor_num] = (rec.cur_hp, max(1, rec.max_hp))

    points = sorted(floor_hp.items())
    if len(points) < 2:
        return ""

    w, h = 760, 150
    pad_l, pad_r, pad_t, pad_b = 38, 16, 14, 24
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    max_f = max(points[-1][0], 1)
    y_max = max(max(hp for _, (_, hp) in points), max_hp, 1)

    def sx(fl: int) -> float:
        return pad_l + (fl / max_f) * plot_w

    def sy(val: int) -> float:
        return pad_t + plot_h - (val / y_max) * plot_h

    hp_poly = " ".join(f"{sx(f):.1f},{sy(cur):.1f}" for f, (cur, _) in points)
    max_poly = " ".join(f"{sx(f):.1f},{sy(mhp):.1f}" for f, (_, mhp) in points)

    return f"""
    <svg viewBox="0 0 {w} {h}" class="hp-chart">
      <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>
      <line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{w - pad_r}" y2="{pad_t + plot_h}" stroke="#475569" stroke-width="1"/>
      <polyline fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="4 3" points="{max_poly}"/>
      <polyline fill="none" stroke="#f97316" stroke-width="2.5" points="{hp_poly}"/>
      <text x="6" y="{pad_t + 8}" fill="#94a3b8" font-size="10">{y_max}</text>
      <text x="14" y="{pad_t + plot_h}" fill="#94a3b8" font-size="10">0</text>
      <text x="{pad_l}" y="{h - 6}" fill="#94a3b8" font-size="10">F0</text>
      <text x="{w - pad_r - 28}" y="{h - 6}" fill="#94a3b8" font-size="10">F{max_f}</text>
    </svg>
    """


def export_html_report(summary: RunSummary, output_path: Path) -> Path:
    """思考の過程（候補手比較・期待HP・読み筋・HPグラフ）を閲覧できる HTML レポートを出力する。"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hp_svg = _build_hp_svg(summary.trace, summary.max_hp)

    trace_json = json.dumps(
        [asdict(r) for r in summary.trace],
        ensure_ascii=False,
    ).replace("</", "<\\/")

    outcome_class = "win" if summary.outcome == "VICTORY" else "loss"
    keys_text = ", ".join(k.upper() for k, v in summary.keys.items() if v) or "なし"
    title = f"Spire Oracle 思考レポート | Seed {summary.seed} (A{summary.ascension})"

    doc = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)}</title>
<style>
  :root {{
    --bg: #0f172a;
    --panel: #1e293b;
    --panel-alt: #0b1222;
    --border: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #f97316;
    --good: #22c55e;
    --bad: #ef4444;
    --info: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px;
    background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Yu Gothic UI", system-ui, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1120px; margin: 0 auto; }}
  h1 {{ margin: 0 0 12px; font-size: 1.5rem; display: flex; align-items: center; gap: 12px; }}
  .badge {{
    font-size: 0.85rem; padding: 3px 10px; border-radius: 999px; font-weight: 700;
  }}
  .badge.win {{ background: rgba(34,197,94,0.2); color: var(--good); border: 1px solid var(--good); }}
  .badge.loss {{ background: rgba(239,68,68,0.2); color: var(--bad); border: 1px solid var(--bad); }}
  .stats {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 10px; margin-bottom: 16px;
  }}
  .card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px 14px;
  }}
  .card .k {{ font-size: 0.78rem; color: var(--muted); }}
  .card .v {{ font-size: 1.18rem; font-weight: 700; margin-top: 2px; }}
  .hp-chart {{ width: 100%; height: auto; display: block; }}
  .controls {{
    display: flex; flex-wrap: wrap; gap: 10px; margin: 16px 0;
    align-items: center;
  }}
  select, input {{
    background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 7px 10px; font-size: 0.9rem;
  }}
  .step-card {{
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 10px; padding: 14px; margin-bottom: 12px;
  }}
  .step-head {{
    display: flex; flex-wrap: wrap; justify-content: space-between;
    gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 8px; margin-bottom: 10px;
  }}
  .phase-tag {{
    display: inline-block; padding: 2px 8px; border-radius: 6px;
    font-size: 0.78rem; font-weight: 700; background: #1d4ed8; color: #dbeafe;
  }}
  .phase-tag.battle {{ background: #9a3412; color: #ffedd5; }}
  .chosen {{ color: var(--accent); font-weight: 700; font-size: 1.02rem; }}
  .reason {{ color: var(--info); font-size: 0.9rem; margin: 4px 0 8px; }}
  .battle-meta {{
    background: var(--panel-alt); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; margin-bottom: 10px; font-size: 0.85rem; color: var(--muted);
  }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #263348; }}
  th {{ color: var(--muted); font-weight: 600; }}
  tr.top {{ background: rgba(249, 115, 22, 0.12); }}
  .pv {{ color: #cbd5e1; font-family: Consolas, monospace; font-size: 0.8rem; }}
</style>
</head>
<body>
<div class="container">
  <h1>
    <span>Slay the Spire ハイブリッド AI 思考レポート</span>
    <span class="badge {outcome_class}">{html.escape(summary.outcome)}</span>
  </h1>
  <div class="stats">
    <div class="card"><div class="k">Seed / 難易度</div><div class="v">{summary.seed} / A{summary.ascension}{'H' if summary.target_heart else ''}</div></div>
    <div class="card"><div class="k">到達地点</div><div class="v">Act {summary.act} / Floor {summary.floor_num}</div></div>
    <div class="card"><div class="k">最終 HP</div><div class="v">{summary.final_hp} / {summary.max_hp}</div></div>
    <div class="card"><div class="k">デッキ / レリック</div><div class="v">{summary.deck_size} 枚 / {summary.relic_count} 個</div></div>
    <div class="card"><div class="k">取得した鍵</div><div class="v">{html.escape(keys_text)}</div></div>
    <div class="card"><div class="k">総ステップ / 時間</div><div class="v">{summary.total_steps} / {summary.elapsed_sec:.2f}s</div></div>
  </div>
  <div class="card">
    <div class="k">フロア別 HP 推移（オレンジ: 現在HP / 点線: 最大HP）</div>
    {hp_svg}
  </div>
  <div class="controls">
    <select id="phaseFilter">
      <option value="ALL">すべての画面</option>
      <option value="BATTLE">戦闘（ミクロ探索）のみ</option>
      <option value="MACRO">非戦闘（マクロ戦略）のみ</option>
      <option value="KEY">重要選択のみ（複数候補）</option>
    </select>
    <input id="floorFilter" type="number" placeholder="フロア指定 (空欄=全て)" min="0" max="60" />
    <input id="textFilter" type="text" placeholder="カード名・行動で検索..." />
    <span id="countLabel" style="color: var(--muted); font-size: 0.88rem;"></span>
  </div>
  <div id="timeline"></div>
</div>
<script>
const TRACE = {trace_json};
const timeline = document.getElementById("timeline");
const phaseFilter = document.getElementById("phaseFilter");
const floorFilter = document.getElementById("floorFilter");
const textFilter = document.getElementById("textFilter");
const countLabel = document.getElementById("countLabel");

function esc(s) {{
  return String(s ?? "").replace(/[&<>"']/g, m => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}}[m]));
}}

function render() {{
  const pf = phaseFilter.value;
  const ff = floorFilter.value.trim();
  const tf = textFilter.value.trim().toLowerCase();

  const filtered = TRACE.filter(r => {{
    if (pf === "BATTLE" && r.phase !== "BATTLE") return false;
    if (pf === "MACRO" && r.phase === "BATTLE") return false;
    if (pf === "KEY" && (!r.candidates || r.candidates.length <= 1)) return false;
    if (ff !== "" && String(r.floor_num) !== ff) return false;
    if (tf !== "") {{
      const hay = (r.chosen_label + " " + r.reason + " " + r.phase).toLowerCase();
      if (!hay.includes(tf)) return false;
    }}
    return true;
  }});

  countLabel.textContent = `表示: ${{filtered.length}} / ${{TRACE.length}} 手（先頭 200 件まで描画）`;
  const slice = filtered.slice(0, 200);
  timeline.innerHTML = slice.map(r => {{
    const isB = r.phase === "BATTLE";
    const phaseLabel = isB ? `BATTLE T${{r.turn}}` : r.phase;
    let battleHtml = "";
    if (isB && r.battle_summary) {{
      const bs = r.battle_summary;
      const mons = (bs.monsters || []).map(m => `${{m.name}}(${{m.hp}}/${{m.max_hp}}, 意図:${{m.intent_damage}}x${{m.intent_hits}})`).join(" / ");
      battleHtml = `<div class="battle-meta">
        エナジー: <b>${{bs.energy}}</b> | ブロック: <b>${{bs.block}}</b> | 予定被ダメ: <b>${{bs.incoming_damage}}</b> | 展開ノード: ${{r.nodes_expanded.toLocaleString()}} (${{r.elapsed_ms}}ms)<br/>
        手札: ${{esc((bs.hand || []).join(", "))}}<br/>
        敵: ${{esc(mons)}}
      </div>`;
    }}
    const rows = (r.candidates || []).map((c, i) => {{
      if (isB) {{
        return `<tr class="${{i === 0 ? 'top' : ''}}">
          <td>#${{i + 1}}</td>
          <td>${{esc(c.label)}}</td>
          <td>${{c.score}}</td>
          <td>${{c.expected_hp}}</td>
          <td>${{c.expected_damage}}</td>
          <td>${{(c.win_rate * 100).toFixed(0)}}%</td>
          <td class="pv">${{esc((c.pv || []).join(" → "))}}</td>
        </tr>`;
      }}
      return `<tr class="${{i === 0 ? 'top' : ''}}">
        <td>#${{i + 1}}</td>
        <td>${{esc(c.label)}}</td>
        <td>${{c.score}}</td>
        <td colspan="4">${{esc(c.reason || "")}}</td>
      </tr>`;
    }}).join("");

    const thead = isB
      ? "<tr><th>順位</th><th>候補手</th><th>スコア</th><th>期待HP</th><th>期待被ダメ</th><th>先読み勝率</th><th>AIの読み筋 (PV)</th></tr>"
      : "<tr><th>順位</th><th>候補手</th><th>スコア</th><th colspan='4'>判断理由</th></tr>";

    return `<div class="step-card">
      <div class="step-head">
        <div>
          <span class="phase-tag ${{isB ? 'battle' : ''}}">${{esc(phaseLabel)}}</span>
          <strong>Step ${{r.step}}</strong> | Act ${{r.act}} Floor ${{r.floor_num}} | HP ${{r.cur_hp}}/${{r.max_hp}} | Gold ${{r.gold}}
        </div>
        <div class="chosen">選択: ${{esc(r.chosen_label)}}</div>
      </div>
      <div class="reason">根拠: ${{esc(r.reason)}}</div>
      ${{battleHtml}}
      <table><thead>${{thead}}</thead><tbody>${{rows}}</tbody></table>
    </div>`;
  }}).join("");
}}

phaseFilter.addEventListener("change", render);
floorFilter.addEventListener("input", render);
textFilter.addEventListener("input", render);
render();
</script>
</body>
</html>
"""
    output_path.write_text(doc, encoding="utf-8")
    return output_path
