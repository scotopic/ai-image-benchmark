from .base import BaseRunner, RunnerConfig


class SD35TurboRunner(BaseRunner):
    config = RunnerConfig(
        name="sd35_turbo",
        hf_id="stabilityai/stable-diffusion-3.5-large-turbo",
        num_inference_steps=4,
        guidance_scale=0.0,
        height=1024,
        width=1024,
    )
