#!/usr/bin/env python3
"""HTTP server wrapping FLUX.2 klein (primary) and Z-Image-Turbo (fallback).

Start:
    cd ~/image-bench && uv run python -m image_bench.serve
    # or with explicit port:
    uv run python -m image_bench.serve --port 18790

Accessible from Docker containers via http://host.docker.internal:18790

Endpoints:
    GET  /health
    POST /generate  {"prompt": "...", "width": 768, "height": 1344, "seed": 42, "model": "flux2_klein"}
"""
from __future__ import annotations

import base64
import io
import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from flask import Flask, jsonify, request

from .runners import REGISTRY
from .runners.base import BaseRunner

DEFAULT_MODEL = "flux2_klein"
FALLBACK_MODEL = "z_image"
DEFAULT_PORT = 18790

app = Flask(__name__)
_loaded: dict[str, BaseRunner] = {}


def _get_runner(model_name: str) -> BaseRunner:
    if model_name not in _loaded:
        cls = REGISTRY.get(model_name)
        if cls is None:
            raise ValueError(f"Unknown model: {model_name!r}. Available: {list(REGISTRY)}")
        print(f"[serve] loading {model_name}...", flush=True)
        runner = cls()
        runner.load()
        _loaded[model_name] = runner
        print(f"[serve] {model_name} ready", flush=True)
    return _loaded[model_name]


@app.get("/health")
def health():
    return jsonify({"status": "ok", "loaded_models": list(_loaded), "available_models": list(REGISTRY)})


@app.post("/generate")
def generate():
    body = request.get_json(force=True, silent=True) or {}

    prompt = (body.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"success": False, "error": "prompt required"}), 400

    width = int(body.get("width", 768))
    height = int(body.get("height", 1344))
    seed = int(body.get("seed", 42))
    requested = body.get("model", DEFAULT_MODEL)

    model_order = [requested]
    if requested == DEFAULT_MODEL and FALLBACK_MODEL != DEFAULT_MODEL:
        model_order.append(FALLBACK_MODEL)

    last_err: str = ""
    for model_name in model_order:
        try:
            runner = _get_runner(model_name)
            t0 = time.perf_counter()
            img = runner.generate(prompt, seed=seed, height=height, width=width)
            elapsed = round(time.perf_counter() - t0, 2)
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            print(f"[serve] generated with {model_name} in {elapsed}s ({width}x{height})", flush=True)
            return jsonify({"success": True, "image_b64": b64, "model_used": model_name, "time_s": elapsed})
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            print(f"[serve] {model_name} failed: {last_err}", flush=True)

    return jsonify({"success": False, "error": last_err or "all models failed"}), 500


def main():
    import argparse

    parser = argparse.ArgumentParser(description="image-bench local HTTP server")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--preload", action="store_true", help="load both models at startup instead of on first request")
    args = parser.parse_args()

    if args.preload:
        for name in [DEFAULT_MODEL, FALLBACK_MODEL]:
            try:
                _get_runner(name)
            except Exception as e:
                print(f"[serve] preload {name} failed: {e}", flush=True)

    print(f"[serve] listening on http://127.0.0.1:{args.port}", flush=True)
    print(f"[serve] primary={DEFAULT_MODEL}  fallback={FALLBACK_MODEL}", flush=True)
    app.run(host="127.0.0.1", port=args.port, threaded=False)


if __name__ == "__main__":
    main()
