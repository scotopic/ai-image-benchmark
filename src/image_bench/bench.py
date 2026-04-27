import argparse
import json
import os
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import yaml  # noqa: E402

from .metrics import PeakMemorySampler, format_bytes  # noqa: E402
from .report import generate_report  # noqa: E402
from .runners import REGISTRY  # noqa: E402


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_prompts(selection: str) -> list[dict]:
    all_prompts = yaml.safe_load((project_root() / "prompts.yaml").read_text())
    if selection == "all":
        return all_prompts
    wanted = set(selection.split(","))
    return [p for p in all_prompts if p["id"] in wanted]


def resolve_models(selection: str) -> list[str]:
    if selection == "all":
        return list(REGISTRY.keys())
    return [m.strip() for m in selection.split(",") if m.strip()]


def _fmt_duration(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m {sec:02d}s"
    if m:
        return f"{m}m {sec:02d}s"
    return f"{sec}s"


def main():
    parser = argparse.ArgumentParser(description="Local image gen benchmark")
    parser.add_argument("--models", default="all", help="comma-separated or 'all'")
    parser.add_argument("--prompts", default="all", help="comma-separated prompt ids or 'all'")
    parser.add_argument("--out", default=None, help="output dir (default: outputs/<ts>)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    models = resolve_models(args.models)
    prompts = load_prompts(args.prompts)

    out_dir = Path(args.out) if args.out else (
        project_root() / "outputs" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(exist_ok=True)
    results_path = out_dir / "results.json"

    total_start = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    results: dict = {
        "models": models,
        "prompts": prompts,
        "seed": args.seed,
        "started_at": started_at,
        "runs": [],
    }

    def save():
        results_path.write_text(json.dumps(results, indent=2))

    model_totals: dict[str, float] = {}

    for model_name in models:
        cls = REGISTRY.get(model_name)
        if cls is None:
            print(f"[skip] unknown model: {model_name}")
            continue

        print(f"\n=== {model_name} ===")
        model_dir = out_dir / "images" / model_name
        model_dir.mkdir(exist_ok=True)

        runner = cls()
        load_time = 0.0
        model_wall_start = time.perf_counter()

        load_start = time.perf_counter()
        try:
            runner.load()
            load_time = time.perf_counter() - load_start
            print(f"  loaded in {load_time:.1f}s")
        except Exception as e:
            load_error = f"{type(e).__name__}: {e}"
            print(f"  LOAD FAILED: {load_error}")
            traceback.print_exc()
            results["runs"].append({
                "model": model_name,
                "error": f"load: {load_error}",
            })
            save()
            continue

        for p in prompts:
            sampler = PeakMemorySampler()
            sampler.start()
            t0 = time.perf_counter()
            run_entry: dict = {
                "model": model_name,
                "prompt_id": p["id"],
                "prompt": p["text"],
                "tier": p["tier"],
                "load_time_s": round(load_time, 2),
            }
            try:
                img = runner.generate(
                    p["text"],
                    seed=args.seed,
                    height=p.get("height"),
                    width=p.get("width"),
                )
                elapsed = time.perf_counter() - t0
                peak = sampler.stop()
                img_path = model_dir / f"{p['id']}.png"
                img.save(img_path)
                run_entry.update({
                    "time_s": round(elapsed, 2),
                    "peak_ram_bytes": peak,
                    "peak_ram_human": format_bytes(peak),
                    "image": str(img_path.relative_to(out_dir)),
                })
                print(f"  {p['id']}: {elapsed:.1f}s, peak {format_bytes(peak)}")
            except Exception as e:
                sampler.stop()
                err = f"{type(e).__name__}: {e}"
                run_entry["error"] = err
                print(f"  {p['id']}: FAILED - {err}")
                traceback.print_exc()

            results["runs"].append(run_entry)
            save()

        runner.unload()
        model_wall = time.perf_counter() - model_wall_start
        model_totals[model_name] = model_wall
        print(f"  --- {model_name} total: {_fmt_duration(model_wall)} (load + {len(prompts)} prompts)")

    total_elapsed = time.perf_counter() - total_start
    results["total_elapsed_s"] = round(total_elapsed, 1)
    results["model_totals_s"] = {k: round(v, 1) for k, v in model_totals.items()}
    results["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()

    print(f"\n{'='*50}")
    print(f"  Per-model wall time (load + generation):")
    for name, t in model_totals.items():
        print(f"    {name:<20} {_fmt_duration(t)}")
    print(f"  {'TOTAL':<20} {_fmt_duration(total_elapsed)}")
    print(f"{'='*50}")

    generate_report(results, out_dir)
    print(f"\nResults: {results_path}\nReport:  {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
