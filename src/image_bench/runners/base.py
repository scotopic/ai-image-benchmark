import gc
from dataclasses import dataclass, field

import torch
from PIL import Image


@dataclass
class RunnerConfig:
    name: str
    hf_id: str
    num_inference_steps: int = 28
    guidance_scale: float = 5.0
    height: int = 1024
    width: int = 1024
    dtype: torch.dtype = field(default=torch.bfloat16)
    extra_kwargs: dict = field(default_factory=dict)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class BaseRunner:
    """Default runner uses diffusers' DiffusionPipeline auto-detection.

    Subclasses should set `config` as a class attribute. Override `load()` or
    `generate()` only if the model needs special handling.
    """

    config: RunnerConfig

    def __init__(self):
        self.pipe = None
        self.device = pick_device()

    def load(self):
        from diffusers import DiffusionPipeline

        self.pipe = DiffusionPipeline.from_pretrained(
            self.config.hf_id,
            torch_dtype=self.config.dtype,
        )
        self.pipe.to(self.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)

    def generate(
        self,
        prompt: str,
        seed: int,
        height: int | None = None,
        width: int | None = None,
    ) -> Image.Image:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        out = self.pipe(
            prompt=prompt,
            num_inference_steps=self.config.num_inference_steps,
            guidance_scale=self.config.guidance_scale,
            height=height or self.config.height,
            width=width or self.config.width,
            generator=generator,
            **self.config.extra_kwargs,
        )
        return out.images[0]

    def unload(self):
        self.pipe = None
        gc.collect()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
