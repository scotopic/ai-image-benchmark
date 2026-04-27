from .base import BaseRunner, RunnerConfig


class ZImageRunner(BaseRunner):
    # Z-Image-Turbo is a distilled 6B model optimized for Apple Silicon.
    # If diffusers' auto-detect fails, the HF repo ships with a custom pipeline;
    # swap load() to use the repo's own loader via trust_remote_code.
    config = RunnerConfig(
        name="z_image",
        hf_id="Tongyi-MAI/Z-Image-Turbo",
        num_inference_steps=8,
        guidance_scale=1.0,
        height=1024,
        width=1024,
    )

    def load(self):
        import torch
        from diffusers import DiffusionPipeline

        self.pipe = DiffusionPipeline.from_pretrained(
            self.config.hf_id,
            torch_dtype=self.config.dtype,
            trust_remote_code=True,
        )
        self.pipe.to(self.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
