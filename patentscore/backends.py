"""Model-agnostic LLM backends for PatentScore evaluation and claim generation.

Supports:
- OpenAI API and any OpenAI-compatible server (vLLM, Ollama, LiteLLM, Azure)
- Anthropic Claude API
- Google Gemini API (``google-genai`` SDK)
- Custom Python callables for local models or offline testing
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class LLMResponse:
    """Structured response returned by an :class:`LLMBackend`."""

    text: str
    model: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    finish_reason: Optional[str] = None


class LLMBackend(ABC):
    """Abstract interface for text-generation backends."""

    model: str

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        """Generate a single completion for ``prompt``."""


class OpenAIBackend(LLMBackend):
    """OpenAI Chat Completions backend (also supports OpenAI-compatible servers)."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAIBackend. "
                "Install it with: pip install openai"
            ) from exc

        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key and not base_url:
            raise ValueError(
                "OPENAI_API_KEY is not set. Pass api_key=... or set the "
                "OPENAI_API_KEY environment variable."
            )

        self.model = model
        self._client = OpenAI(
            api_key=resolved_key or "EMPTY",
            base_url=base_url,
            timeout=timeout,
        )

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if seed is not None:
            kwargs["seed"] = seed

        completion = self._client.chat.completions.create(**kwargs)
        choice = completion.choices[0]
        usage = getattr(completion, "usage", None)
        return LLMResponse(
            text=choice.message.content or "",
            model=getattr(completion, "model", self.model) or self.model,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            finish_reason=getattr(choice, "finish_reason", None),
        )


class AnthropicBackend(LLMBackend):
    """Anthropic Messages API backend (e.g., ``claude-3-5-haiku-latest``)."""

    def __init__(
        self,
        model: str = "claude-3-5-haiku-latest",
        api_key: Optional[str] = None,
        timeout: float = 120.0,
    ) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise ImportError(
                "The 'anthropic' package is required for AnthropicBackend. "
                "Install it with: pip install anthropic"
            ) from exc

        resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not resolved_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Pass api_key=... or set the "
                "ANTHROPIC_API_KEY environment variable."
            )

        self.model = model
        self._client = Anthropic(api_key=resolved_key, timeout=timeout)

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        del seed  # Anthropic Messages API does not expose a seed parameter.
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = self._client.messages.create(**kwargs)
        text_parts = [
            block.text for block in response.content if getattr(block, "type", None) == "text"
        ]
        usage = getattr(response, "usage", None)
        return LLMResponse(
            text="\n".join(text_parts),
            model=getattr(response, "model", self.model) or self.model,
            prompt_tokens=getattr(usage, "input_tokens", None),
            completion_tokens=getattr(usage, "output_tokens", None),
            finish_reason=getattr(response, "stop_reason", None),
        )


class GeminiBackend(LLMBackend):
    """Google Gemini API backend using the ``google-genai`` SDK."""

    def __init__(
        self,
        model: str = "gemini-1.5-flash",
        api_key: Optional[str] = None,
    ) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise ImportError(
                "The 'google-genai' package is required for GeminiBackend. "
                "Install it with: pip install google-genai"
            ) from exc

        resolved_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Pass api_key=... "
                "or set the environment variable."
            )

        self.model = model
        self._client = genai.Client(api_key=resolved_key)
        self._types = types

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        config_kwargs: dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if seed is not None:
            config_kwargs["seed"] = seed

        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self._types.GenerateContentConfig(**config_kwargs),
        )
        usage = getattr(response, "usage_metadata", None)
        finish_reason = None
        candidates = getattr(response, "candidates", None)
        if candidates:
            finish_reason = str(getattr(candidates[0], "finish_reason", "")) or None
        return LLMResponse(
            text=getattr(response, "text", "") or "",
            model=self.model,
            prompt_tokens=getattr(usage, "prompt_token_count", None),
            completion_tokens=getattr(usage, "candidates_token_count", None),
            finish_reason=finish_reason,
        )


class CallableBackend(LLMBackend):
    """Adapter wrapping any user-supplied callable ``fn(prompt) -> str``."""

    def __init__(
        self,
        fn: Callable[[str], str],
        model: str = "custom-callable",
    ) -> None:
        self._fn = fn
        self.model = model

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        seed: Optional[int] = None,
    ) -> LLMResponse:
        del system_prompt, temperature, max_tokens, seed
        text = self._fn(prompt)
        return LLMResponse(text=text, model=self.model, finish_reason="stop")


def create_backend(
    provider: str = "openai",
    model: Optional[str] = None,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> LLMBackend:
    """Instantiate an :class:`LLMBackend` by provider name."""
    normalized = provider.strip().lower()
    if normalized in ("openai", "openai-compatible", "vllm", "ollama"):
        return OpenAIBackend(
            model=model or "gpt-4o-mini",
            api_key=api_key,
            base_url=base_url,
        )
    if normalized == "anthropic":
        return AnthropicBackend(
            model=model or "claude-3-5-haiku-latest",
            api_key=api_key,
        )
    if normalized in ("gemini", "google"):
        return GeminiBackend(
            model=model or "gemini-1.5-flash",
            api_key=api_key,
        )
    raise ValueError(
        f"Unsupported provider '{provider}'. Choose from: openai, anthropic, gemini."
    )
