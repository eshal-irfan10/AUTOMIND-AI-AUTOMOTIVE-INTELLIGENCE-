from ai.fast_retrieval import fast_retrieve_cars
from ai.llm_helpers import call_openai, openai_available, parse_crew_sections
from ai.rag_service import load_cars


def _local_advisor(budget: float | None) -> str:
    return (
        "Car Advisor: Prioritize Toyota RAV4 or Hyundai Tucson for balanced family SUV value, "
        "or Toyota Camry for sedan efficiency."
    )


def _local_finance(budget: float | None) -> str:
    if budget:
        return (
            "Finance Agent: Target strong resale brands (Toyota, Honda). Plan 15-20% down. "
            f"Budget ceiling: ${budget:,.0f} USD."
        )
    return "Finance Agent: Set a clear budget including insurance and maintenance."


def _local_analyst() -> str:
    cars = load_cars()
    rising = [car["name"] for car in cars if car["market_trend"] == "Rising"][:3]
    stable = [car["name"] for car in cars if car["market_trend"] == "Stable"][:3]
    return (
        f"Market Analyst: Rising demand — {', '.join(rising)}. "
        f"Stable resale — {', '.join(stable)}."
    )


def _local_mechanic() -> str:
    return (
        "Mechanic Expert: Hybrids lower fuel surprises. Trucks need higher fuel and tire budgets."
    )


def _run_crew_openai_fast(query: str, context: str, budget: float | None) -> tuple[str, dict[str, str]]:
    system = (
        "You are AutoMind multi-agent crew. Be concise (2-3 sentences per agent). "
        "Use ONLY the provided context. Use exactly these markdown headings:\n"
        "## Car Advisor\n## Finance Agent\n## Market Analyst\n## Mechanic Expert"
    )
    user = (
        f"Budget: {budget or 'not specified'}\n"
        f"Question: {query}\n\nContext:\n{context[:3000]}"
    )
    full = call_openai(system, user, max_tokens=650)
    sections = parse_crew_sections(full)

    if not any(sections.values()):
        sections = {
            "car_advisor": full,
            "finance_agent": "",
            "market_analyst": "",
            "mechanic_expert": "",
        }

    answer = (
        f"## Recommendation\n{sections.get('car_advisor', '')}\n\n"
        f"## Finance View\n{sections.get('finance_agent', '')}\n\n"
        f"## Market View\n{sections.get('market_analyst', '')}\n\n"
        f"## Ownership Notes\n{sections.get('mechanic_expert', '')}"
    )
    return answer, sections


def run_crew_analysis(
    query: str,
    budget: float | None = None,
    car_type: str | None = None,
) -> dict:
    search_query = query
    if car_type:
        search_query += f" {car_type}"
    if budget:
        search_query += f" under ${budget:,.0f}"

    context, sources = fast_retrieve_cars(search_query, top_k=4)

    if openai_available():
        answer, agent_outputs = _run_crew_openai_fast(query, context, budget)
        mode = "crewai+openai-fast"
    else:
        agent_outputs = {
            "car_advisor": _local_advisor(budget),
            "finance_agent": _local_finance(budget),
            "market_analyst": _local_analyst(),
            "mechanic_expert": _local_mechanic(),
        }
        answer = (
            f"## Recommendation\n{agent_outputs['car_advisor']}\n\n"
            f"## Finance View\n{agent_outputs['finance_agent']}\n\n"
            f"## Market View\n{agent_outputs['market_analyst']}\n\n"
            f"## Ownership Notes\n{agent_outputs['mechanic_expert']}"
        )
        mode = "crewai-local-fast"

    return {
        "answer": answer,
        "sources": sources,
        "agents_used": [
            "Car Advisor Agent",
            "Finance Agent",
            "Market Analyst Agent",
            "Mechanic Expert Agent",
            "Lead Orchestrator",
        ],
        "agent_outputs": agent_outputs,
        "mode": mode,
    }
