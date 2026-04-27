from .base import BaseRunner, RunnerConfig


class Flux2KleinRunner(BaseRunner):
    # FLUX.2 klein is a distilled variant tuned for very few steps.
    # HF ID may be `FLUX.2-klein` or `FLUX.2-klein-4B`; update if download fails.
    config = RunnerConfig(
        name="flux2_klein",
        hf_id="black-forest-labs/FLUX.2-klein-4B",
        num_inference_steps=4,
        guidance_scale=0.0,
        height=1024,
        width=1024,
    )
