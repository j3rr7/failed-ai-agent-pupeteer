import os
from typing import Optional

from .base_provider import BaseLLMProvider
from .kilo_provider import OpenAIProvider
from .ollama_provider import OllamaProvider


class LLMProviderFactory:
    """Factory to create appropriate LLM provider based on configuration."""

    SUPPORTED_PROVIDERS = {"kilo", "ollama"}

    @staticmethod
    def create(
        provider: str = "kilo",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **kwargs,
    ) -> BaseLLMProvider:
        """
        Create LLM provider instance.

        Args:
            provider: Provider name - "kilo" (OpenAI-compatible) or "ollama" (local)
            api_key: API key (falls back to environment variables)
            base_url: Custom endpoint URL
            **kwargs: Additional provider-specific options

        Returns:
            Configured LLM provider instance

        Raises:
            ValueError: If provider is not supported or required credentials are missing
        """
        provider = provider.lower()

        if provider == "kilo":
            key = api_key or os.getenv("OPENAI_API_KEY")
            if not key:
                raise ValueError("OpenAI API key required")
            return OpenAIProvider(
                api_key=key, base_url=base_url or "https://api.kilo.ai/api/gateway"
            )

        elif provider == "ollama":
            # Ollama usually doesn't need API key locally, but support it for remote/auth setups
            key = api_key or os.getenv("OLLAMA_API_KEY")  # Optional
            return OllamaProvider(
                base_url=base_url or os.getenv("OLLAMA_BASE_URL", "https://ollama.com"),
                api_key=key,
                openai_compatible=kwargs.get("openai_compatible", False),
                timeout=kwargs.get("timeout", 2000),  # Local models can be slower
            )

        else:
            raise ValueError(f"Unknown provider: {provider}")

    @staticmethod
    def from_env() -> BaseLLMProvider:
        """Auto-configure from environment variables"""
        provider_type = os.getenv("LLM_PROVIDER", "kilo").lower()

        return LLMProviderFactory.create(
            provider=provider_type,
            api_key=os.getenv("LLM_API_KEY"),
            base_url=os.getenv("LLM_BASE_URL"),
            openai_compatible=os.getenv("OLLAMA_OPENAI_COMPATIBLE", "false").lower()
            == "true",
        )
