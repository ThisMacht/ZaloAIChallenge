"""Deterministic vLLM inference backends (Single-Model + Multi-LoRA & Dual-Model Ensemble).

Engineered for NVIDIA Blackwell (`sm_120`: Molab RTX Pro 6000 96GB & Competition 2x RTX 5090 64GB)
with greedy decoding by default and Automatic Prefix Caching.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any

from datamate.agent.context import prepare_chat_prompts
from datamate.agent.generation_evidence import native_generate


@dataclass
class VLLMConfig:
    model_name_or_path: str
    revision: str | None = None
    tensor_parallel_size: int = 1
    gpu_memory_utilization: float = 0.88
    max_model_len: int = 16384
    dtype: str = "bfloat16"
    quantization: str | None = None
    enable_prefix_caching: bool = True
    enable_thinking: bool = True
    seed: int = 42
    lora_paths: dict[str, str] = field(default_factory=dict)
    max_lora_rank: int = 64
    trust_remote_code: bool = True
    temperature: float = 0.0


class VLLMChatBackend:
    """vLLM chat backend supporting prefix caching, multi-LoRA routing, and thinking-fallback on repair."""

    def __init__(
        self,
        model_name_or_path: str | VLLMConfig,
        *,
        revision: str | None = None,
        tensor_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.88,
        max_model_len: int = 16384,
        dtype: str = "bfloat16",
        quantization: str | None = None,
        enable_prefix_caching: bool = True,
        enable_thinking: bool = True,
        seed: int = 42,
        lora_adapters: dict[str, str] | None = None,
        lora_paths: dict[str, str] | None = None,
        max_lora_rank: int = 64,
        trust_remote_code: bool = True,
        temperature: float = 0.0,
    ) -> None:
        from vllm import LLM  # Lazy import so CPU-only unit tests run without GPU/vLLM installed

        if isinstance(model_name_or_path, VLLMConfig):
            cfg = model_name_or_path
        else:
            merged_loras = dict(lora_paths or lora_adapters or {})
            cfg = VLLMConfig(
                model_name_or_path=model_name_or_path,
                revision=revision,
                tensor_parallel_size=tensor_parallel_size,
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                dtype=dtype,
                quantization=quantization,
                enable_prefix_caching=enable_prefix_caching,
                enable_thinking=enable_thinking,
                seed=seed,
                lora_paths=merged_loras,
                max_lora_rank=max_lora_rank,
                trust_remote_code=trust_remote_code,
                temperature=temperature,
            )

        self.cfg = cfg
        enable_lora = bool(cfg.lora_paths)
        llm_kwargs: dict[str, Any] = {
            "model": cfg.model_name_or_path,
            "revision": cfg.revision,
            "tensor_parallel_size": cfg.tensor_parallel_size,
            "gpu_memory_utilization": cfg.gpu_memory_utilization,
            "max_model_len": cfg.max_model_len,
            "dtype": cfg.dtype,
            "enable_prefix_caching": cfg.enable_prefix_caching,
            "trust_remote_code": cfg.trust_remote_code,
            "enable_lora": enable_lora,
        }
        if cfg.quantization:
            llm_kwargs["quantization"] = cfg.quantization
        if enable_lora:
            llm_kwargs["max_lora_rank"] = cfg.max_lora_rank

        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self._lora_reqs: dict[str, Any] = {}
        self.generation_calls = 0
        self.generation_evidence_dir: Path | None = None
        if enable_lora:
            from vllm.lora.request import LoRARequest

            # Deduplicate identical adapter paths under shared LoRA int IDs so vLLM caches 1 adapter copy in VRAM!
            unique_paths: dict[str, tuple[int, str]] = {}
            for role_key, lpath in sorted(cfg.lora_paths.items()):
                if lpath not in unique_paths:
                    idx = len(unique_paths) + 1
                    unique_paths[lpath] = (idx, f"adapter_{idx}")
                int_id, ad_name = unique_paths[lpath]
                self._lora_reqs[role_key] = LoRARequest(
                    lora_name=ad_name,
                    lora_int_id=int_id,
                    lora_path=lpath,
                )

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
        max_tokens: int = 3072,
    ) -> list[str]:
        self.last_generation_metadata: list[dict[str, Any] | None] = [None] * len(conversations)
        if not conversations:
            return []
        from vllm import SamplingParams

        accepted, results = prepare_chat_prompts(
            self.tokenizer, conversations,
            input_budget=self.cfg.max_model_len - max_tokens,
            enable_thinking=self.cfg.enable_thinking,
        )
        for index, response in enumerate(results):
            if response:
                self.last_generation_metadata[index] = {"skipped": True, "reason": "context_budget"}
        if not accepted:
            return results
        prompts = [prompt for _, prompt in accepted]

        sp = SamplingParams(
            n=1,
            temperature=self.cfg.temperature,
            top_p=1.0,
            max_tokens=max_tokens,
            seed=self.cfg.seed,
        )
        lora_req = self._lora_reqs.get(role)
        outputs = self._generate_native(prompts, sp, lora_req)
        if len(outputs) != len(accepted) or any(len(out.outputs) != 1 for out in outputs):
            raise ValueError("k1 backend requires exactly one output per accepted prompt")
        for (index, prompt), out in zip(accepted, outputs):
            sample = out.outputs[0]
            results[index] = sample.text
            self.last_generation_metadata[index] = {
                "prompt_tokens": len(out.prompt_token_ids), "tokens_generated": len(sample.token_ids),
                "max_new_tokens": max_tokens, "ended_with_eos": sample.finish_reason == "stop",
                "hit_token_limit": sample.finish_reason == "length",
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "sampling": {"n": sp.n, "temperature": sp.temperature, "top_p": sp.top_p, "seed": sp.seed},
            }
            if getattr(self, 'generation_evidence_dir', None) is not None:
                self.last_generation_metadata[index]['native_call'] = self.generation_calls
        return results

    def _generate_native(self, prompts, params, lora_req):
        self.generation_calls += 1
        directory = getattr(self, 'generation_evidence_dir', None)
        path = Path(directory) / f'call_{self.generation_calls:06d}.json' if directory is not None else None
        return native_generate(self.llm, prompts, params, evidence_path=path, lora_request=lora_req)

    def generate_candidates_batch(self, conversations, *, role='default', max_tokens=640):
        """Research-only native n=3 initial wave; repairs keep the flat k1 API."""
        from vllm import SamplingParams

        accepted, skipped = prepare_chat_prompts(
            self.tokenizer, conversations, input_budget=self.cfg.max_model_len - max_tokens,
            enable_thinking=self.cfg.enable_thinking)
        results = [list(skipped) for _ in range(3)]
        metadata = [[dict(skipped=True, reason='context_budget') if response else None
                     for response in skipped] for _ in range(3)]
        self.last_candidate_metadata = metadata
        if not accepted:
            return results
        params = SamplingParams(n=3, temperature=self.cfg.temperature, top_p=1.0,
                                max_tokens=max_tokens, seed=self.cfg.seed)
        outputs = self._generate_native([p for _, p in accepted], params, self._lora_reqs.get(role))
        if len(outputs) != len(accepted):
            raise ValueError('n3 request cardinality differs')
        for (index, prompt), out in zip(accepted, outputs):
            expected_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            if (out.prompt != prompt or list(out.prompt_token_ids) != list(expected_tokens)
                    or len(out.outputs) != 3 or sorted(c.index for c in out.outputs) != [0, 1, 2]):
                raise ValueError('n3 prompt/order/token IDs or completion indices differ')
            for child in out.outputs:
                if len(child.token_ids) > max_tokens:
                    raise ValueError('n3 decode budget exceeded')
                results[child.index][index] = child.text
                metadata[child.index][index] = dict(
                    prompt_tokens=len(out.prompt_token_ids), tokens_generated=len(child.token_ids),
                    max_new_tokens=max_tokens, ended_with_eos=child.finish_reason == 'stop',
                    hit_token_limit=child.finish_reason == 'length',
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    native_call=self.generation_calls, candidate_index=child.index,
                    effective_seed=self.cfg.seed + child.index,
                    seed_provenance='vLLM 0.26 child-seed rule, not worker RNG measurement',
                    sampling=dict(n=3, temperature=params.temperature, top_p=1.0, seed=params.seed))
        return results

    def close(self) -> None:
        import gc

        self.llm = None
        gc.collect()


class DualModelVLLMBackend:
    """True two-model ensemble backend (e.g. Qwen3.5-9B for SQL + Auditor, Qwen3.5-4B for Pandas; 14.31B <= 15.0B)."""

    def __init__(
        self,
        primary_backend: VLLMChatBackend | None = None,
        secondary_backend: VLLMChatBackend | None = None,
        *,
        primary: VLLMChatBackend | None = None,
        auditor: VLLMChatBackend | None = None,
    ) -> None:
        p = primary_backend or primary
        s = secondary_backend or auditor
        if p is None or s is None:
            raise ValueError("DualModelVLLMBackend requires both primary and secondary/auditor backends.")
        self.primary = p
        self.secondary = s

    def generate_batch(
        self,
        conversations: list[list[dict[str, str]]],
        *,
        role: str = "default",
        max_tokens: int = 3072,
    ) -> list[str]:
        backend = self.secondary if role == "pandas" else self.primary
        outputs = backend.generate_batch(conversations, role=role, max_tokens=max_tokens)
        self.last_generation_metadata = backend.last_generation_metadata
        return outputs

    def close(self) -> None:
        self.primary.close()
        self.secondary.close()
