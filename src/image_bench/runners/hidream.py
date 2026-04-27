from .base import BaseRunner, RunnerConfig


class HiDreamRunner(BaseRunner):
    # HiDream-I1-Full's model_index.json declares LLaMA 3.1 as text_encoder_4
    # but doesn't ship those weights — they must be injected at construction.
    config = RunnerConfig(
        name="hidream",
        hf_id="HiDream-ai/HiDream-I1-Full",
        num_inference_steps=50,
        guidance_scale=5.0,
        height=1024,
        width=1024,
    )

    llama_id = "meta-llama/Meta-Llama-3.1-8B-Instruct"

    def load(self):
        import torch
        from diffusers import HiDreamImagePipeline
        from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

        tokenizer_4 = PreTrainedTokenizerFast.from_pretrained(self.llama_id)
        text_encoder_4 = LlamaForCausalLM.from_pretrained(
            self.llama_id,
            torch_dtype=self.config.dtype,
            output_hidden_states=True,
            output_attentions=True,
        )

        self.pipe = HiDreamImagePipeline.from_pretrained(
            self.config.hf_id,
            tokenizer_4=tokenizer_4,
            text_encoder_4=text_encoder_4,
            torch_dtype=self.config.dtype,
        )
        # HiDream's weights (~60 GB total) + activations can OOM a 96 GB Mac
        # when other processes are using RAM. Keep the transformer/VAE on MPS
        # but swap text encoders in/out as needed.
        try:
            self.pipe.enable_model_cpu_offload()
        except Exception:
            self.pipe.to(self.device)
        if hasattr(self.pipe, "set_progress_bar_config"):
            self.pipe.set_progress_bar_config(disable=True)
