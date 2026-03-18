# skills/base.py
from abc import ABC, abstractmethod
from typing import Any, Dict


class Skill(ABC):
    """Skills are tools Agents can use to interact with external systems"""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def description(self) -> str:
        pass

    @abstractmethod
    async def execute(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Execute the skill and return results"""
        pass
