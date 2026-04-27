from pathlib import Path
from statistics import mean, median

from jinja2 import Template

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>image-bench report</title>
<style>
  body { font-family: -apple-system, system-ui, sans-serif; margin: 24px; background: #fafafa; color: #222; }
  h1 { font-size: 20px; margin: 0 0 4px; }
  h2 { font-size: 16px; margin-top: 28px; }
  p.sub { color: #666; margin-top: 0; }
  table { border-collapse: collapse; background: white; }
  th, td { border: 1px solid #ddd; padding: 8px; font-size: 12px; text-align: center; vertical-align: top; }
  th { background: #f0f0f0; position: sticky; top: 0; z-index: 1; }
  td.prompt { text-align: left; max-width: 200px; }
  td.prompt small { color: #666; }
  img { max-width: 220px; max-height: 220px; display: block; margin: 0 auto 4px; border-radius: 4px; }
  .time { font-weight: 600; color: #0a5; }
  .ram { color: #555; font-size: 11px; }
  .err { color: #c33; font-size: 11px; white-space: pre-wrap; max-width: 220px; }
  .summary th, .summary td { text-align: left; }
  .grid-wrap { overflow-x: auto; }
</style>
</head>
<body>
<h1>image-bench report</h1>
<p class="sub">Seed {{ seed }} · {{ n_success }} / {{ n_total }} cells succeeded · total run time: <b>{{ total_elapsed }}</b></p>

<h2>Summary</h2>
<table class="summary">
  <thead>
    <tr>
      <th>Model</th>
      <th>Success</th>
      <th>Mean time</th>
      <th>Median time</th>
      <th>Min / max</th>
      <th>Peak RAM</th>
      <th>Load time</th>
      <th>Model total</th>
    </tr>
  </thead>
  <tbody>
    {% for m in models %}
    <tr>
      <td><b>{{ m }}</b></td>
      <td>{{ stats[m].success }} / {{ stats[m].total }}</td>
      <td>{{ stats[m].mean_time }}</td>
      <td>{{ stats[m].median_time }}</td>
      <td>{{ stats[m].min_time }} / {{ stats[m].max_time }}</td>
      <td>{{ stats[m].peak_ram }}</td>
      <td>{{ stats[m].load_time }}</td>
      <td>{{ stats[m].model_total }}</td>
    </tr>
    {% endfor %}
  </tbody>
</table>

<h2>Comparison grid</h2>
<div class="grid-wrap">
<table>
  <thead>
    <tr>
      <th>Prompt</th>
      {% for m in models %}<th>{{ m }}</th>{% endfor %}
    </tr>
  </thead>
  <tbody>
    {% for p in prompts %}
    <tr>
      <td class="prompt"><b>T{{ p.tier }} · {{ p.id }}</b><br><small>{{ p.text }}</small></td>
      {% for m in models %}
        {% set cell = cells.get(m + '|' + p.id) %}
        <td>
          {% if cell and cell.get('image') %}
            <img src="{{ cell.image }}" loading="lazy">
            <div class="time">{{ cell.time_s }}s</div>
            <div class="ram">{{ cell.peak_ram_human }}</div>
          {% elif cell and cell.get('error') %}
            <div class="err">{{ cell.error }}</div>
          {% else %}
            <div class="err">—</div>
          {% endif %}
        </td>
      {% endfor %}
    </tr>
    {% endfor %}
  </tbody>
</table>
</div>
</body>
</html>
"""


def _fmt_bytes(n: int) -> str:
    x = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if x < 1024:
            return f"{x:.1f}{unit}"
        x /= 1024
    return f"{x:.1f}PB"


def _fmt_time(s: float) -> str:
    return f"{s:.1f}s"


def _fmt_duration(s: float) -> str:
    s = int(s)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def generate_report(results: dict, out_dir: Path) -> Path:
    models = results["models"]
    prompts = results["prompts"]
    runs = results["runs"]

    cells = {}
    per_model: dict[str, list] = {m: [] for m in models}

    for r in runs:
        m = r.get("model")
        pid = r.get("prompt_id")
        if pid is not None:
            cells[f"{m}|{pid}"] = r
            if "time_s" in r:
                per_model.setdefault(m, []).append(r)

    stats = {}
    for m in models:
        total = len(prompts)
        ok_runs = per_model.get(m, [])
        if ok_runs:
            times = [r["time_s"] for r in ok_runs]
            rams = [r["peak_ram_bytes"] for r in ok_runs]
            model_total = results.get("model_totals_s", {}).get(m)
            stats[m] = {
                "success": len(ok_runs),
                "total": total,
                "mean_time": _fmt_time(mean(times)),
                "median_time": _fmt_time(median(times)),
                "min_time": _fmt_time(min(times)),
                "max_time": _fmt_time(max(times)),
                "peak_ram": _fmt_bytes(max(rams)),
                "load_time": _fmt_time(ok_runs[0].get("load_time_s", 0)),
                "model_total": _fmt_duration(model_total) if model_total else "—",
            }
        else:
            stats[m] = {
                "success": 0,
                "total": total,
                "mean_time": "—",
                "median_time": "—",
                "min_time": "—",
                "max_time": "—",
                "peak_ram": "—",
                "load_time": "—",
                "model_total": "—",
            }

    n_total = len(models) * len(prompts)
    n_success = sum(s["success"] for s in stats.values())

    total_s = results.get("total_elapsed_s")
    html = Template(TEMPLATE).render(
        models=models,
        prompts=prompts,
        cells=cells,
        stats=stats,
        seed=results.get("seed", 42),
        n_total=n_total,
        n_success=n_success,
        total_elapsed=_fmt_duration(total_s) if total_s else "—",
    )
    report_path = out_dir / "report.html"
    report_path.write_text(html)
    return report_path
