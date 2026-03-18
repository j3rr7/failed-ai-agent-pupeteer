# core/ollama_provider.py
from typing import Any, Dict, List, Optional

import aiohttp

from .base_provider import BaseLLMProvider


class OllamaProvider(BaseLLMProvider):
    """
    Ollama API provider
    Supports both native Ollama format and OpenAI-compatible mode
    """

    def __init__(
        self,
        base_url: str = "https://ollama.com",  # Default local Ollama
        api_key: Optional[str] = None,
        openai_compatible: bool = False,  # Set True for /v1/chat/completions endpoints
        timeout: int = 2000,
    ):
        super().__init__(base_url, api_key, timeout)
        self.openai_compatible = openai_compatible

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = "glm-5",  # Default Ollama model
        temperature: float = 0.6,
        max_tokens: Optional[int] = 256,
        response_format: Optional[Dict] = None,
    ) -> str:

        if self.openai_compatible:
            # Use OpenAI-compatible endpoint (if Ollama configured with OPENAI_API_KEY env or reverse proxy)
            return await self._openai_compatible_call(
                messages, model, temperature, max_tokens, response_format
            )
        else:
            # Use native Ollama /api/chat endpoint
            return await self._native_call(
                messages, model, temperature, max_tokens, response_format
            )

    async def _native_call(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: Optional[int],
        response_format: Optional[Dict],
    ) -> str:
        """Native Ollama API format"""
        url = f"{self.base_url}/api/chat"

        payload = {
            "model": model,
            "messages": messages,
            "stream": False,  # Critical: disable streaming for JSON parsing
            "options": {
                "temperature": temperature,
            },
        }

        if max_tokens:
            payload["options"]["num_predict"] = max_tokens

        # Ollama doesn't natively support response_format like OpenAI,
        # but we can prompt-engineer JSON mode or use format parameter if available
        if response_format and response_format.get("type") == "json_object":
            # Some Ollama versions support format: json
            payload["format"] = "json"

        async with self.session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=self.timeout)
        ) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise Exception(f"Ollama API Error {resp.status}: {error_text}")

            result = await resp.json()
            # Ollama native returns: {"message": {"role": "assistant", "content": "..."}}
            return result["message"]["content"]

    async def _openai_compatible_call(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: Optional[int],
        response_format: Optional[Dict],
    ) -> str:
        """OpenAI-compatible endpoint (e.g., Ollama with --api-key or proxies)"""
        url = f"{self.base_url}/v1/chat/completions"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }

        if max_tokens:
            payload["max_tokens"] = max_tokens
        if response_format:
            payload["response_format"] = response_format

        async with self.session.post(
            url, json=payload, timeout=aiohttp.ClientTimeout(total=self.timeout)
        ) as resp:
            if resp.status != 200:
                error_text = await resp.text()
                raise Exception(
                    f"Ollama(OpenAI-compatible) Error {resp.status}: {error_text}"
                )

            result = await resp.json()
            return result["choices"][0]["message"]["content"]

    async def structured_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.6,
        max_tokens: Optional[int] = 256,
        json_schema: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Override for Ollama: Some versions need explicit JSON prompting
        since native format support varies
        """
        import json

        # If using native API without formal json mode, append system prompt
        if not self.openai_compatible and messages[0]["role"] == "system":
            messages[0]["content"] += (
                "\n\nYou must respond with valid JSON only. No markdown, no explanation."
            )

        try:
            response = await self.chat_completion(
                messages=messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format={"type": "json_object"} if json_schema else None,
            )
            return json.loads(response)
        except json.JSONDecodeError as e:
            # Fallback: Try to extract JSON from markdown code blocks
            import re

            json_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", response)
            if json_match:
                return json.loads(json_match.group(1))
            raise Exception(
                f"Failed to parse JSON from Ollama response: {e}\nResponse: {response}"
            )

    def get_default_model(self) -> str:
        return "glm-5"

    async def list_models(self) -> List[str]:
        """Utility: List available Ollama models"""
        url = f"{self.base_url}/api/tags"
        async with self.session.get(url) as resp:
            if resp.status == 200:
                result = await resp.json()
                return [m["name"] for m in result.get("models", [])]
            return []
