# agents/base.py
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from core.base_provider import BaseLLMProvider


class BaseAgent(ABC):
    """Base class for all AI agents"""

    def __init__(self, client: BaseLLMProvider, model: Optional[str] = None):
        self.client = client
        self.model = model
        self.instruction = self._load_instruction()

    @property
    @abstractmethod
    def agent_name(self) -> str:
        pass

    @property
    @abstractmethod
    def prompt_file(self) -> str:
        """Path to system prompt txt file"""
        pass

    def _load_instruction(self) -> str:
        """Load system prompt from file"""
        if os.path.exists(self.prompt_file):
            with open(self.prompt_file, "r") as f:
                return f.read()
        return self._default_instruction()

    @abstractmethod
    def _default_instruction(self) -> str:
        """Fallback instruction if file not found"""
        pass

    async def run(self, user_input: Dict[str, Any]) -> Dict[str, Any]:
        """Main execution loop"""
        messages = [
            {"role": "system", "content": self.instruction},
            {"role": "user", "content": self._format_input(user_input)},
        ]

        response = await self._call_llm(messages)
        return self._parse_output(response)

    async def _call_llm(self, messages: List[Dict[str, str]], json_mode: bool = True):
        if json_mode:
            return await self.client.structured_completion(
                messages=messages,
                model=self.model
            )
        return await self.client.chat_completion(
            messages=messages,
            model=self.model
        )
    @abstractmethod
    def _format_input(self, user_input: Dict[str, Any]) -> str:
        """Convert dict to prompt string"""
        pass

    @abstractmethod
    def _parse_output(self, raw_response: Any) -> Dict[str, Any]:
        """Parse LLM output to structured data"""
        pass
