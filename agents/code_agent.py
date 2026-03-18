# agents/code_agent.py
import json
from typing import Any, Dict, List

from .base import BaseAgent


class PuppeteerCodeAgent(BaseAgent):
    """Agent 2: Generates actual Puppeteer code from intents"""

    agent_name = "CodeSynthesizer"
    prompt_file = "prompts/puppeteer_system.txt"

    def _default_instruction(self) -> str:
        return """You are a Puppeteer-core expert. Generate TypeScript/JavaScript code for browser testing.

Context:
- Using puppeteer-core (not full puppeteer)
- Connecting to Lightpanda via CDP: browserWSEndpoint: "ws://127.0.0.1:9222"
- Always use waitUntil: "networkidle0"
- Generate modular, commented code
- Handle errors with try-catch blocks
- Return JSON with: { "code": "string", "explanation": "string", "risks": ["string"] }

Template structure:
```typescript
const browser = await puppeteer.connect({ browserWSEndpoint: "ws://127.0.0.1:9222" });
const context = await browser.createBrowserContext();
const page = await context.newPage();
try {
    // generated steps
} catch (e) {
    await page.screenshot({path: 'error.png'});
    throw e;
} finally {
    await page.close();
    await context.close();
    await browser.disconnect();
}
```"""

    def _format_input(self, user_input: Dict[str, Any]) -> str:
        intents = user_input.get("intents", [])
        url = user_input.get("url")
        selectors = user_input.get("selectors", {})  # from selector skill

        prompt = f"""Generate Puppeteer test script for:
URL: {url}

Test Steps:
{
            json.dumps(
                [
                    {
                        "action": i.action,
                        "target": i.target_description,
                        "selector": selectors.get(
                            i.target_description, "AUTO_GENERATE"
                        ),
                        "data": i.data,
                        "expected": i.expected_result,
                    }
                    for i in intents
                ],
                indent=2,
            )
        }

Requirements:
1. Use the provided selectors where available, generate robust ones where not
2. Add explicit waits between actions
3. Include assertions for expected results
4. Generate TypeScript code compatible with Lightpanda

Output JSON only."""
        return prompt

    def _parse_output(self, raw_response: Dict[str, Any]) -> Dict[str, Any]:
        """Parse code generation response from LLM.
        
        Args:
            raw_response: Raw JSON response from LLM
            
        Returns:
            Dictionary with code, explanation, and risks
        """
        return {
            "code": raw_response.get("code", ""),
            "explanation": raw_response.get("explanation", ""),
            "risks": raw_response.get("risks") or [],
        }
