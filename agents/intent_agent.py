# agents/intent_agent.py
import json
from typing import Any, Dict

from models.schemas import TestIntent, TestIntentType

from .base import BaseAgent


class IntentAgent(BaseAgent):
    """Agent 1: Converts natural language questions to structured test intents"""

    agent_name = "IntentAnalyzer"
    prompt_file = "prompts/intent_system.txt"

    def _default_instruction(self) -> str:
        return """You are a test intent analyzer. Convert user questions about web testing into structured JSON.

Rules:
1. Identify the action type: click, input, navigate, assert_visibility, assert_content, extract_data
2. Describe the target element in simple terms
3. Note any specific data (text to input, values to check)
4. Return valid JSON only

Example Input: "Click the login button and check if dashboard loads"
Example Output:
{
    "steps": [
        {
            "action": "click",
            "target_description": "login button",
            "expected_result": "navigates to dashboard"
        },
        {
            "action": "assert_visibility",
            "target_description": "dashboard welcome message",
            "selector_hint": "[data-testid='welcome']"
        }
    ]
}"""

    def _format_input(self, user_input: Dict[str, Any]) -> str:
        return f"""URL: {user_input["url"]}
Questions to test: {json.dumps(user_input["questions"], indent=2)}
Available resources: {json.dumps(user_input.get("resources", []), indent=2)}

Convert these into structured test intents as JSON."""

    def _parse_output(self, raw_response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse and validate LLM output against TestIntent schema.
        
        Args:
            raw_response: Raw JSON response from LLM
            
        Returns:
            Dictionary with validated list of TestIntent objects
        """
        steps = raw_response.get("steps", [])
        if not steps:
            print("Warning: No steps found in LLM response")
            return {"intents": []}
            
        validated: list[TestIntent] = []
        for i, step in enumerate(steps):
            try:
                intent = TestIntent(**step)
                validated.append(intent)
            except Exception as e:
                print(f"Invalid intent at step {i}: {e}, data: {step}")
                
        return {"intents": validated}
