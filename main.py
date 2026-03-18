import asyncio
import os
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv

from agents.code_agent import PuppeteerCodeAgent
from agents.intent_agent import IntentAgent
from core.factory import LLMProviderFactory
from models.schemas import TestStep, TestWorkflow
from skills.browser_skill import BrowserAnalysisSkill

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
if env_path.exists():
    load_dotenv(dotenv_path=env_path)


class PuppeteerWorkflowOrchestrator:
    """Main workflow coordinating agents and skills for Puppeteer test generation.
    
    Supports multiple LLM providers: "kilo" (OpenAI-compatible), "ollama" (local models).
    """

    def __init__(
        self,
        provider: str = "kilo",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        **provider_kwargs,
    ):
        self.provider_type = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.provider_kwargs = provider_kwargs

    async def create_test(
        self, url: str, questions: List[str], resources: Optional[Dict] = None
    ) -> TestWorkflow:
        """End-to-end workflow: Questions → Intent → Selectors → Code
        
        Args:
            url: The target URL to test
            questions: List of natural language test questions
            resources: Optional additional resources/context
            
        Returns:
            TestWorkflow containing the generated test steps and script
            
        Raises:
            ValueError: If provider configuration is invalid
            Exception: If LLM call or processing fails
        """
        resources = resources or {}
        
        provider = LLMProviderFactory.create(
            provider=self.provider_type,
            api_key=self.api_key,
            base_url=self.base_url,
            **self.provider_kwargs,
        )
        
        async with provider as client:
            # Initialize agents
            intent_agent = IntentAgent(client, model=self.model)
            code_agent = PuppeteerCodeAgent(client, model=self.model)
            browser_skill = BrowserAnalysisSkill()

            print(
                f"🤖 Using Provider: {self.provider_type} | Model: {self.model or client.get_default_model()}"
            )
            print("🧠 Step 1: Analyzing intents...")

            intent_result = await intent_agent.run(
                {"url": url, "questions": questions, "resources": resources}
            )

            print(f"   Found {len(intent_result['intents'])} test intents")

            # Step 2: Gather selectors using Browser Skill
            print("🔍 Step 2: Analyzing DOM for selectors...")
            selectors_map: Dict[str, str] = {}
            for intent in intent_result["intents"]:
                if intent.target_description:
                    dom_analysis = await browser_skill.execute(
                        {"url": url, "target": intent.target_description}
                    )
                    if dom_analysis.get("success"):
                        selectors_map.update(dom_analysis.get("suggested_selectors", {}))

            # Step 3: Generate Code
            print("💻 Step 3: Generating Puppeteer code...")
            code_result = await code_agent.run(
                {
                    "url": url,
                    "intents": intent_result["intents"],
                    "selectors": selectors_map,
                }
            )

            # Build workflow object
            workflow = TestWorkflow(
                url=url,
                steps=[
                    TestStep(step_number=i + 1, intent=intent)
                    for i, intent in enumerate(intent_result["intents"])
                ],
                generated_script=code_result.get("code"),
            )

            print("\n✅ Generated Script:\n")
            print(code_result.get("code", "[No code generated]"))
            risks = code_result.get("risks", [])
            if risks:
                print(f"\n⚠️  Risks identified: {risks}")

            return workflow


async def main() -> None:
    """Run proof of concept."""
    orchestrator = PuppeteerWorkflowOrchestrator(
        provider="kilo",
        model="kilo-auto/free",
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    try:
        # Run with configured provider
        workflow = await orchestrator.create_test(
            url="http://fe.server.lan/",
            questions=[
                "Can you test the login functionality with valid and invalid credentials? Make sure to check for error messages and successful login indicators. valid credentials: code: demo, username: demo, password: Admin123!. invalid credentials: code: demo, username: invalid, password: invalid",
            ],
        )

        # Save output
        filename = f"generated_test_{orchestrator.provider_type}.ts"
        with open(filename, "w", encoding="utf-8") as f:
            f.write(workflow.generated_script or "")

        print(f"\n💾 Saved to {filename}")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
