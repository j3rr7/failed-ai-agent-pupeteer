import json, re
from typing import Any, Dict, List, Optional

import aiohttp

from .base_provider import BaseLLMProvider


class OpenAIProvider(BaseLLMProvider):
    """Standard OpenAI API provider"""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.kilo.ai/api/gateway",
    ):
        super().__init__(base_url, api_key)

    async def chat_completion(
        self,
        messages: List[Dict[str, str]],
        model: str = "kilo-auto/free",
        temperature: float = 0.6,
        max_tokens: Optional[int] = None,
        response_format: Optional[Dict] = None,
    ) -> str:  # Returns string, not dict

        url = f"{self.base_url}/chat/completions"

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
                raise Exception(f"OpenAI API Error {resp.status}: {error_text}")

            result = await resp.json()
            print(f"OpenAI API Response: {result}")
            
            try:
                content = result["choices"][0]["message"]["content"]
                
                # Remove markdown fences (```json ... ```) to get clean JSON string
                cleaned = re.sub(r'^```(?:json)?\s*|\s*```$', '', content.strip())
                
                # Optional: Validate it's valid JSON before returning
                # Remove this if you want to return raw content even when invalid
                # json.loads(cleaned)  # Just validates, doesn't change 'cleaned'
                
                return cleaned
                
            except (KeyError, IndexError, TypeError) as e:
                raise Exception(f"Malformed API response: {result}") from e
            except json.JSONDecodeError as e:
                raise Exception(f"Invalid JSON in content: {content[:200]}...") from e
    def get_default_model(self) -> str:
        return "kilo-auto/free"
