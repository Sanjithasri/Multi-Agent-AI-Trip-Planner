
import os
import threading
import time
from pathlib import Path

from dotenv import load_dotenv

from crewai import Agent, LLM
from tools import TrackingSerperDevTool, get_search_tool


# =========================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =========================================================

load_dotenv(Path(__file__).resolve().with_name(".env"), override=True)


# =========================================================
# 2. LLM CONFIGURATION
# =========================================================

def get_ollama_config() -> tuple[str, str, int]:
    """Return the validated local Ollama model, endpoint, and context size."""
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider != "ollama":
        raise ValueError(
            f"Unsupported LLM_PROVIDER: {provider}. This application uses Ollama."
        )

    model_name = os.getenv("OLLAMA_MODEL", "llama3.2:3b").strip()
    for prefix in ("ollama_chat/", "ollama/"):
        if model_name.startswith(prefix):
            model_name = model_name[len(prefix):]
            break
    if not model_name:
        raise ValueError("OLLAMA_MODEL cannot be empty.")

    base_url = os.getenv(
        "OLLAMA_BASE_URL", "http://localhost:11434"
    ).strip().rstrip("/")
    if not base_url:
        raise ValueError("OLLAMA_BASE_URL cannot be empty.")

    try:
        # 4096 (was 2560): the planner prompt (briefs + format spec + CrewAI
        # system prompt) plus up to ~1250 output tokens overflows 2560, which
        # forces CrewAI's context-window summarization (an extra LLM call) or
        # silent truncation. The same value is used for every agent so Ollama
        # never reloads the model between calls.
        context_length = int(os.getenv("OLLAMA_CONTEXT_LENGTH", "4096"))
    except ValueError as exc:
        raise ValueError(
            "OLLAMA_CONTEXT_LENGTH must be a positive integer."
        ) from exc
    if context_length < 1:
        raise ValueError("OLLAMA_CONTEXT_LENGTH must be a positive integer.")

    return model_name, base_url, context_length


_LLM_CACHE: dict[tuple[str, str, int, int], LLM] = {}

# Real LLM usage counters (every call goes through the instrumented wrapper below).
LLM_STATS = {"calls": 0, "seconds": 0.0}
_LLM_STATS_LOCK = threading.Lock()


def reset_llm_stats() -> None:
    with _LLM_STATS_LOCK:
        LLM_STATS["calls"] = 0
        LLM_STATS["seconds"] = 0.0


def _instrument_llm(llm: LLM) -> LLM:
    """Count and time every call() on this LLM instance (no behaviour change)."""
    original_call = llm.call

    def counted_call(*args, **kwargs):
        start = time.perf_counter()
        try:
            return original_call(*args, **kwargs)
        finally:
            with _LLM_STATS_LOCK:
                LLM_STATS["calls"] += 1
                LLM_STATS["seconds"] += time.perf_counter() - start

    try:
        llm.call = counted_call
    except Exception:
        pass  # instrumentation is best effort
    return llm


def get_llm(max_tokens: int = 950) -> LLM:
    """Configure and reuse CrewAI's LiteLLM integration for the local Ollama model."""
    model_name, base_url, context_length = get_ollama_config()
    cache_key = (model_name, base_url, context_length, max_tokens)
    if cache_key not in _LLM_CACHE:
        _LLM_CACHE[cache_key] = _instrument_llm(LLM(
            model=f"ollama_chat/{model_name}",
            is_litellm=True,
            base_url=base_url,
            context_window_size=context_length,
            temperature=0.2,
            timeout=300,
            max_tokens=max_tokens,
            additional_params={
                "num_ctx": context_length,
                "keep_alive": "15m",
            },
        ))
    return _LLM_CACHE[cache_key]


# =========================================================
# 3. CREATE FOUR AI AGENTS
# =========================================================

def create_agents(search_tool: TrackingSerperDevTool | None = None):

    # Reuse cached LLM instances sharing the same warm local Ollama model
    research_llm = get_llm(max_tokens=200)
    try:
        planner_tokens = int(os.getenv("TRIP_PLANNER_MAX_TOKENS", "1250"))
    except ValueError:
        planner_tokens = 1250
    planner_llm = get_llm(max_tokens=planner_tokens)

    # Keep search_tool initialized for compatibility; run_trip_planner uses it
    # to fetch live Serper results upfront and avoid slow ReAct tool loops on 3B models.
    if search_tool is None:
        search_tool = get_search_tool()
    verbose = os.getenv("CREW_VERBOSE", "false").strip().lower() == "true"

    # -----------------------------------------------------
    # AGENT 1: DESTINATION AND LOGISTICS RESEARCHER
    # -----------------------------------------------------

    destination_researcher = Agent(

        role="Destination and Logistics Researcher",

        goal=(
            "Research destination highlights, weather, best visiting times, "
            "and local transportation options concisely."
        ),

        backstory=(
            "Experienced travel researcher specializing in destination "
            "attractions, seasonal weather, advisories, and local transit."
        ),

        tools=[],

        llm=research_llm,

        verbose=verbose,

        allow_delegation=False,

        respect_context_window=True,

        max_iter=1
    )

    # -----------------------------------------------------
    # AGENT 2: FLIGHT AND ACCOMMODATION SPECIALIST
    # -----------------------------------------------------

    accommodation_specialist = Agent(

        role="Flight and Accommodation Specialist",

        goal=(
            "Find realistic intercity transport (prioritizing trains, buses, "
            "and road for domestic trips) and 3 suitable accommodations within budget."
        ),

        backstory=(
            "Travel booking specialist in domestic trains/buses, flights, and "
            "boutique/budget hotel pricing. You clearly label estimated vs. listed prices."
        ),

        tools=[],

        llm=research_llm,

        verbose=verbose,

        allow_delegation=False,

        respect_context_window=True,

        max_iter=1
    )

    # -----------------------------------------------------
    # AGENT 3: LOCAL EXPERIENCES AND FOOD CURATOR
    # -----------------------------------------------------

    experience_curator = Agent(

        role="Local Experiences and Food Curator",

        goal=(
            "Discover attractions, hidden gems, local experiences, "
            "and regional food matching the traveler's preferences."
        ),

        backstory=(
            "Local destination curator who groups attractions, food, "
            "and cultural experiences by area to minimize transit."
        ),

        tools=[],

        llm=research_llm,

        verbose=verbose,

        allow_delegation=False,

        respect_context_window=True,

        max_iter=1
    )

    # -----------------------------------------------------
    # AGENT 4: LEAD ITINERARY AND BUDGET PLANNER
    # -----------------------------------------------------

    itinerary_planner = Agent(

        role="Lead Itinerary and Budget Planner",

        goal=(
            "Synthesize the research into a complete day-by-day travel "
            "itinerary in Markdown with an estimated trip budget."
        ),

        backstory=(
            "Senior travel planner. You combine specialist research into a "
            "complete multi-day travel itinerary with transport, stays, meals, "
            "daily expenses, and total budget. You always output a complete "
            "travel itinerary and never treat it as a math puzzle or ask questions."
        ),

        # This agent uses the research results
        # provided by the previous three agents.
        # No additional search tool is assigned.

        tools=[],

        llm=planner_llm,

        verbose=verbose,

        allow_delegation=False,

        respect_context_window=True,

        max_iter=1
    )

    # -----------------------------------------------------
    # RETURN ALL FOUR AGENTS
    # -----------------------------------------------------

    return (
        destination_researcher,
        accommodation_specialist,
        experience_curator,
        itinerary_planner
    )
