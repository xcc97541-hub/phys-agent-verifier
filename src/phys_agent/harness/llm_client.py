"""LLM backend abstraction: local Hugging Face GPU Qwen2.5-7B-Instruct + deterministic Mock."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class BaseLLMClient:
    model_id: str = "base"

    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 512) -> LLMResponse:
        raise NotImplementedError


class ScriptedMockLLMClient(BaseLLMClient):
    """Deterministic scripted LLM client for unit & state-machine integration tests."""

    def __init__(self, responses: list[str], model_id: str = "mock-llm") -> None:
        self.model_id = model_id
        self._responses = list(responses)
        self._cursor = 0
        self.received_messages: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 512) -> LLMResponse:
        self.received_messages.append([dict(m) for m in messages])
        text = self._responses[min(self._cursor, len(self._responses) - 1)]
        self._cursor += 1
        p_tok = sum(len(m["content"].split()) for m in messages)
        c_tok = max(1, len(text.split()))
        return LLMResponse(text=text, prompt_tokens=p_tok, completion_tokens=c_tok, latency_s=0.001)


class TransformersLocalLLMClient(BaseLLMClient):
    """Real open-source LLM inference client on Colab/local GPU via Hugging Face transformers."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-7B-Instruct",
        dtype: str = "bfloat16",
        do_sample: bool = False,
        seed: int = 42,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id
        self.do_sample = bool(do_sample)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(dtype, torch.bfloat16)
        vram_gb = (
            torch.cuda.get_device_properties(0).total_memory / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        self.hardware_info = {"gpu_name": gpu_name, "vram_gb": round(vram_gb, 2)}

        print(f"[LLM] Loading '{model_id}' on {gpu_name} ({vram_gb:.1f} GB VRAM) ...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        if torch.cuda.is_available() and vram_gb < 19.5:
            from transformers import BitsAndBytesConfig

            compute_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            quant_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dt,
            )
            self.hardware_info["effective_precision"] = f"nf4_4bit({compute_dt})"
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=quant_cfg,
                device_map="auto",
            )
        else:
            if not torch.cuda.is_available():
                torch_dtype = torch.float32
            elif torch_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                torch_dtype = torch.float16
            self.hardware_info["effective_precision"] = str(torch_dtype)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch_dtype,
                device_map="auto",
            )
        self.model.eval()
        self._torch = torch
        print(
            f"[LLM] Loaded '{model_id}' ({self.hardware_info['effective_precision']}) successfully.",
            flush=True,
        )

    def chat(self, messages: list[dict[str, str]], max_new_tokens: int = 512) -> LLMResponse:
        torch = self._torch
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer([prompt_text], return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs.input_ids.shape[1])

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(max_new_tokens),
            "do_sample": self.do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if not self.do_sample:
            # Explicit greedy settings to silence generation-config temperature warnings
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency = time.perf_counter() - t0

        new_ids = output_ids[0, prompt_len:]
        completion_len = int(new_ids.shape[0])
        text = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=completion_len,
            latency_s=latency,
        )
