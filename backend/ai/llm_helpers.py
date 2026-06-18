import os
import re

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
_client = None


def openai_available() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI

        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def call_openai(system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
    response = _get_client().chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content or ""


def parse_crew_sections(text: str) -> dict[str, str]:
    patterns = {
        "car_advisor": r"(?:##\s*)?Car Advisor[:\s]*\n?(.*?)(?=(?:##\s*)?(?:Finance|Market|Mechanic)|$)",
        "finance_agent": r"(?:##\s*)?Finance(?: Agent)?[:\s]*\n?(.*?)(?=(?:##\s*)?(?:Market|Mechanic)|$)",
        "market_analyst": r"(?:##\s*)?Market(?: Analyst)?[:\s]*\n?(.*?)(?=(?:##\s*)?Mechanic|$)",
        "mechanic_expert": r"(?:##\s*)?Mechanic(?: Expert)?[:\s]*\n?(.*?)$",
    }
    sections: dict[str, str] = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        sections[key] = match.group(1).strip() if match else ""
    return sections
