from .base import BaseRunner, RunnerConfig


class FluxSchnellRunner(BaseRunner):
    config = RunnerConfig(
        name="flux_schnell",
        hf_id="black-forest-labs/FLUX.1-schnell",
        num_inference_steps=4,
        guidance_scale=0.0,
        height=1024,
        width=1024,
    )
