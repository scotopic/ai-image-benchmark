# image-bench

Benchmarks 7 commercial-friendly image generation models on Apple Silicon (tested on a 96 GB Mac Studio), producing a side-by-side visual + performance report.

## Models

| Key | HF ID | License |
|---|---|---|
| `flux_schnell` | `black-forest-labs/FLUX.1-schnell` | Apache 2.0 |
| `flux2_klein` | `black-forest-labs/FLUX.2-klein` | Apache 2.0 |
| `sd35_turbo` | `stabilityai/stable-diffusion-3.5-large-turbo` | SAI Community |
| `chroma` | `lodestones/Chroma1-HD` | Apache 2.0 |
| `z_image` | `Tongyi-MAI/Z-Image-Turbo` | Apache 2.0 |
| `lumina` | `Alpha-VLLM/Lumina-Image-2.0` | Apache 2.0 |

> **HiDream-I1-Full** was removed from the default set — it needs LLaMA 3.1 (32 GB extra) as a separate download and exceeds comfortable memory limits on a 96 GB Mac at 1024x1024. The runner file `src/image_bench/runners/hidream.py` is kept for reference if you want to re-enable it; register it in `runners/__init__.py` and download both repos.

## Setup

```bash
cd ~/image-bench
uv venv --python 3.11
uv sync
```

### Accept gated licenses

SD 3.5 Large Turbo requires accepting the license on HuggingFace before download:

1. Visit https://huggingface.co/stabilityai/stable-diffusion-3.5-large-turbo and click **Agree**
2. `uv run huggingface-cli login` with a read token

### Download models (~120 GB)

```bash
./scripts/download_models.sh
```

## Run

**Smoke test** (one model, one prompt):
```bash
uv run python -m image_bench.bench --models flux2_klein --prompts simple_object
```

**Full matrix** (7 models × 6 prompts = 42 images, ~45–90 min):
```bash
uv run python -m image_bench.bench --models all --prompts all
```

**Subset:**
```bash
uv run python -m image_bench.bench --models flux_schnell,sd35_turbo --prompts text_in_image,fine_detail
```

## View report

```bash
open outputs/<latest>/report.html
```

Grid shows each model × prompt cell with thumbnail, generation time, and peak RAM. Summary table above shows mean/median/max per model.

## Notes

- `PYTORCH_ENABLE_MPS_FALLBACK=1` is set automatically for ops not yet MPS-native.
- Runs are sequential — one model loaded at a time — so peak RAM reflects single-model reality.
- `results.json` is written incrementally, so Ctrl-C or a crash mid-run still leaves usable partial results.
- If a model's HuggingFace ID is wrong (bleeding-edge releases rename frequently), edit the `hf_id` in the corresponding `src/image_bench/runners/*.py` file and re-run.
