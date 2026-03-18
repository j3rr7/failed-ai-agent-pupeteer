from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class TestIntentType(str, Enum):
    CLICK = "click"
    INPUT = "input"
    NAVIGATE = "navigate"
    ASSERT_VISIBILITY = "assert_visibility"
    ASSERT_CONTENT = "assert_content"
    EXTRACT_DATA = "extract_data"


class TestIntent(BaseModel):
    action: TestIntentType
    target_description: str  # "the login button"
    selector_hint: Optional[str] = None  # user provided selector
    expected_result: Optional[str] = None
    data: Optional[Dict] = None  # input values, etc.


class TestStep(BaseModel):
    step_number: int
    intent: TestIntent
    generated_selector: Optional[str] = None
    puppeteer_code: Optional[str] = None
    fallback_selectors: List[str] = []


class TestWorkflow(BaseModel):
    url: str
    steps: List[TestStep]
    generated_script: Optional[str] = None
    documentation: Optional[str] = None
