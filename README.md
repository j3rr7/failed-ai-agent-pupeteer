```plaintext
puppeteer_ai_agent/
├── agents/
│   ├── __init__.py
│   ├── base.py          # Abstract agent
│   ├── intent_agent.py  # Parses questions → structured intent
│   └── code_agent.py    # Generates Puppeteer code
├── skills/
│   ├── __init__.py
│   ├── base.py          # Skill interface
│   └── browser_skill.py # DOM fetching for selector generation
├── prompts/
│   ├── intent_system.txt
│   └── puppeteer_system.txt
├── core/
│   ├── __init__.py
│   └── openai_client.py # AIOHTTP implementation
├── models/
│   ├── __init__.py
│   └── schemas.py       # Pydantic models
└── main.py              # Orchestrator
```
