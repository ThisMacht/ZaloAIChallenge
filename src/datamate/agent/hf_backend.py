"""Deterministic Batched HuggingFace Transformers + SDPA/Flash Backend (`bf16`, `sm_120`-native).

Zero JIT-compilation startup (~8s load on NVIDIA Blackwell + CUDA 13.0), native `PeftModel` LoRA
support, length-grouped left-padded batched greedy decoding (`do_sample=False`), and early code-fence
stopping so a single sequence never wastes tail decode steps once all batch items have emitted `RESULT`.
"""

from __future__ import annotations

import gc
import os
import time
from typing import Any

from datamate.agent.context import prepare_chat_prompts


class HFTransformersChatBackend:
    """Deterministic `do_sample=False` batched chat backend using PyTorch SDPA (`cuDNN FlashAttention`)."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        revision: str | None = None,
        lora_path: str | None = None,
        batch_size: int = 8,
        enable_thinking: bool = False,
        max_input_tokens: int = 32768,
        max_context_tokens: int | None = None,
        device: str = "cuda:0",
        output_style: str = "python",
        add_generation_prompt: bool = True,
        prompt_suffix: str = "",
        allow_tf32: bool | None = None,
    ) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self.model_name_or_path = model_name_or_path
        self.revision = revision
        self.lora_path = lora_path
        self.batch_size = batch_size
        self.enable_thinking = enable_thinking
        self.max_input_tokens = max_input_tokens
        self.device = device
        if output_style not in {'python','sql_answer','deepanalyze'}:
            raise ValueError('Unsupported model output style')
        self.output_style=output_style
        self.add_generation_prompt=add_generation_prompt
        self.prompt_suffix=prompt_suffix

        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, revision=revision)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = AutoConfig.from_pretrained(model_name_or_path, revision=revision)
        # Hybrid recurrent-state arithmetic may use FP32 even for BF16 weights.
        # Keep full FP32 matmul precision unless explicitly benchmarking TF32.
        self.allow_tf32 = config.model_type!='qwen3_5' if allow_tf32 is None else allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32
        torch.backends.cudnn.allow_tf32 = self.allow_tf32
        loader = AutoModelForCausalLM
        if config.model_type in {"qwen3_5", "gemma3", "gemma4", "gemma4_unified"}:
            from transformers import AutoModelForImageTextToText
            loader = AutoModelForImageTextToText
        attention: str | dict[str, str] = "sdpa"
        if config.model_type == "gemma4":
            # The pinned Transformers audio tower has no SDPA dispatcher.
            # Keep the text decoder on SDPA without changing or dropping weights.
            attention = {"": "sdpa", "text_config": "sdpa", "vision_config": "sdpa", "audio_config": "eager"}
        base = loader.from_pretrained(
            model_name_or_path,
            revision=revision,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            device_map={"": device},
            attn_implementation=attention,
        )
        if lora_path:
            from peft import PeftModel

            base = PeftModel.from_pretrained(base, lora_path, is_trainable=False)
        base.eval()
        self.model = base
        text_config = getattr(base.config, "text_config", base.config)
        model_limit = getattr(text_config, "max_position_embeddings", 32768)
        self.max_context_tokens = min(model_limit, max_context_tokens or model_limit)

    def close(self) -> None:
        import torch

        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _render_prompt(self, messages: list[dict[str, str]], enable_thinking: bool) -> str:
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

    def generate_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        role: str = "default",
        max_tokens: int = 640,
    ) -> list[str]:
        self.last_generation_metadata: list[dict[str, Any] | None] = [None] * len(conversations)
        if not conversations:
            return []
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        indexed, ordered_outputs = prepare_chat_prompts(
            self.tokenizer,
            conversations,
            input_budget=min(self.max_input_tokens, self.max_context_tokens - max_tokens),
            enable_thinking=self.enable_thinking,
            add_generation_prompt=self.add_generation_prompt,
            prompt_suffix=self.prompt_suffix,
        )
        # Group similarly sized complete prompts, then restore exact question order.
        indexed.sort(key=lambda pair: len(pair[1]))
        for index, response in enumerate(ordered_outputs):
            if response:
                self.last_generation_metadata[index] = {"skipped": True, "reason": "context_budget"}

        tokenizer = self.tokenizer
        eos_id = tokenizer.eos_token_id
        configured_eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        eos_ids = configured_eos if configured_eos is not None else eos_id
        eos_ids = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids]) - {None}
        style=self.output_style
        # Gemma's reasoning-channel delimiters are special tokens. Preserve them
        # so the extractor can reject an unfinished thought rather than execute it.
        preserve_channels = getattr(self.model.config, 'model_type', '').startswith('gemma4')

        class _AllCodeBlocksClosedCriteria(StoppingCriteria):
            """Stop batch generation early once every sequence has emitted EOS or closed a ``` block with RESULT."""

            def __init__(self, prompt_len: int) -> None:
                super().__init__()
                self.prompt_len = prompt_len
                self.step = 0

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
                self.step += 1
                if self.step % 10 != 0:
                    return False
                for row in input_ids:
                    gen = row[self.prompt_len :]
                    if any((gen == token).any() for token in eos_ids):
                        continue
                    txt = tokenizer.decode(gen, skip_special_tokens=style=='python' and not preserve_channels)
                    if style=='deepanalyze' and any(tag in txt for tag in ['</Code>','</Answer>']):
                        continue
                    if style=='sql_answer' and '</answer>' in txt.lower():
                        continue
                    from datamate.agent.executor import final_response_text
                    cleaned=final_response_text(txt)
                    if cleaned is None:
                        return False
                    if style=='python' and cleaned.count("```") >= 2 and "RESULT" in cleaned:
                        continue
                    return False
                return True

        for start in range(0, len(indexed), self.batch_size):
            chunk_pairs = indexed[start : start + self.batch_size]
            chunk_prompts = [p for _, p in chunk_pairs]
            enc = tokenizer(
                chunk_prompts,
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=False,
            ).to(self.device)
            p_len = enc["input_ids"].shape[1]
            stop_crit = StoppingCriteriaList([_AllCodeBlocksClosedCriteria(p_len)])
            started = time.perf_counter()
            progress = os.environ.get("DATAMATE_PROGRESS") == "1"
            if progress:
                print(f"[generation] role={role} batch={start // self.batch_size + 1} "
                      f"questions={len(chunk_pairs)} input_tokens={p_len} max_new_tokens={max_tokens}", flush=True)

            with torch.inference_mode():
                out_ids = self.model.generate(
                    **enc,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=list(eos_ids) if eos_ids else eos_id,
                    stopping_criteria=stop_crit,
                    use_cache=True,
                )
            for (orig_idx, prompt), row in zip(chunk_pairs, out_ids):
                new_ids = row[p_len:]
                new_ids = new_ids.tolist() if hasattr(new_ids, "tolist") else list(new_ids)
                eos_position = next((index for index, token in enumerate(new_ids) if token in eos_ids), None)
                tokens_generated = len(new_ids) if eos_position is None else eos_position + 1
                self.last_generation_metadata[orig_idx] = {
                    "prompt_tokens": len(tokenizer.encode(prompt, add_special_tokens=False)),
                    "tokens_generated": tokens_generated, "max_new_tokens": max_tokens,
                    "ended_with_eos": eos_position is not None,
                    "hit_token_limit": eos_position is None and len(new_ids) >= max_tokens,
                }
                ordered_outputs[orig_idx] = tokenizer.decode(new_ids, skip_special_tokens=style=='python' and not preserve_channels)
            if progress:
                print(f"[generation] role={role} batch={start // self.batch_size + 1} "
                      f"finished_seconds={time.perf_counter() - started:.2f}", flush=True)

        return ordered_outputs


class DualHFTransformersBackend:
    """Two-model ensemble backend on HF Transformers SDPA (e.g. Qwen3-8B + Qwen3-4B = 12.21B <= 15.0B)."""

    def __init__(self, primary: HFTransformersChatBackend, secondary: HFTransformersChatBackend) -> None:
        self.primary = primary
        self.secondary = secondary

    def close(self) -> None:
        self.primary.close()
        self.secondary.close()

    def generate_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        role: str = "default",
        max_tokens: int = 640,
    ) -> list[str]:
        backend = self.secondary if role == "pandas" else self.primary
        outputs = backend.generate_batch(conversations, role=role, max_tokens=max_tokens)
        self.last_generation_metadata = backend.last_generation_metadata
        return outputs
