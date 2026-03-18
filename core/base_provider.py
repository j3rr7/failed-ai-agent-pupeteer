from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type

import aiohttp


class BaseLLMProvider(ABC):
    """Abstract base for LLM providers (OpenAI, Ollama, etc.)."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, timeout: int = 2000):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self) -> "BaseLLMProvider":
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self.session = aiohttp.ClientSession(headers=headers)
        return self

    async def __aexit__(
        self, 
        exc_type: Optional[Type[BaseException]], 
        exc_val: Optional[BaseException], 
        exc_tb: Any
    ) -> None:
        if self.session:
            await self.session.close()

    @abstractmethod
    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict[str, str]] = None,
    ) -> str:
        """Returns raw string response (JSON or text).
        
        Args:
            messages: List of message dicts with 'role' and 'content' keys
            model: Model identifier to use
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            response_format: Optional response format specification
            
        Returns:
            Raw string response from the LLM
        """
        pass

    @abstractmethod
    def get_default_model(self) -> str:
        """Return provider-specific default model identifier."""
        pass

    async def structured_completion(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Get structured JSON response from LLM.
        
        Args:
            messages: List of message dicts
            model: Model identifier
            temperature: Sampling temperature
            max_tokens: Maximum tokens
            json_schema: Optional JSON schema for validation
            
        Returns:
            Parsed JSON response as dictionary
            
        Raises:
            json.JSONDecodeError: If response is not valid JSON
        """
        import json
        
        response = await self.chat_completion(
            messages=messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"} if json_schema else None,
        )

        return json.loads(response)
