from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

import requests
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

from .config import settings


# ---------- Common message + base interface ----------
@dataclass
class Message:
    role: str  # 'system' | 'user' | 'assistant'
    content: str

class LLMBackend:
    def generate(self, messages: List[Message]) -> str:
        raise NotImplementedError


# ---------- Hugging Face backend (GPU-aware, chat template-aware) ----------
class HFBackend(LLMBackend):
    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.HF_MODEL_NAME

        # dtype selection (bfloat16 default is great for RTX 50xx)
        try:
            import torch
            dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
            torch_dtype = dtype_map.get(settings.TORCH_DTYPE.lower(), torch.bfloat16)
        except Exception:
            torch_dtype = None

        # tokenizer first (needed to apply chat template)
        self.tok = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=settings.TRUST_REMOTE_CODE)

        # load model (standard path; if you later add GPTQ/4bit branches, put them here)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            device_map=settings.DEVICE_MAP,            # "auto" puts it on your RTX 5090
            torch_dtype=torch_dtype,                   # bf16/ fp16 / fp32
            trust_remote_code=settings.TRUST_REMOTE_CODE,
        )

        # generation pipeline
        self.pipe = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tok,
            max_new_tokens=settings.HF_MAX_NEW_TOKENS,
            do_sample=True,
            temperature=settings.HF_TEMPERATURE,
            top_p=settings.HF_TOP_P,
        )

    def _chat_prompt(self, messages: List[Message]) -> str:
        # Use chat template if the tokenizer provides one (Qwen/Mistral/Llama instruct models do)
        if hasattr(self.tok, "apply_chat_template"):
            chat = [{"role": m.role, "content": m.content} for m in messages]
            return self.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        # fallback (older non-chat models)
        prompt = ""
        for m in messages:
            prompt += f"[{m.role.upper()}]: {m.content}\n"
        prompt += "[ASSISTANT]:"
        return prompt

    def generate(self, messages: List[Message]) -> str:
        prompt = self._chat_prompt(messages)
        out = self.pipe(prompt)[0]["generated_text"]
        # If a chat template was used, generated_text contains prompt + completion
        return out[len(prompt):].strip()


# ---------- OpenAI/OpenRouter-compatible backend ----------
class OpenAIBackend(LLMBackend):
    def __init__(self, model: Optional[str] = None):
        self.base_url = settings.OPENAI_BASE_URL.rstrip("/")
        self.api_key = settings.OPENAI_API_KEY
        self.model = model or settings.OPENAI_MODEL

    def generate(self, messages: List[Message]) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "messages": [m.__dict__ for m in messages],
            "temperature": settings.OPENAI_TEMPERATURE,
            "max_tokens": settings.OPENAI_MAX_TOKENS,
        }
        resp = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]


# ---------- factory ----------
def get_backend() -> LLMBackend:
    if settings.BACKEND == "openai":
        return OpenAIBackend()
    return HFBackend()
