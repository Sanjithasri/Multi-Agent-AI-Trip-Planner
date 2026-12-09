from concurrent.futures import ThreadPoolExecutor
import json
import os
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from crewai import Crew, Process

from agents import LLM_STATS, create_agents, get_ollama_config, reset_llm_stats
from tasks import create_tasks
from tools import SerperAPIError, get_search_tool


def check_ollama():
    """Raise a clear error unless Ollama and the configured model are ready."""
    model_name, base_url, _ = get_ollama_config()

    try:
        with urlopen(f"{base_url}/api/tags", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, TimeoutError) as exc:
        raise RuntimeError(
            f"Cannot connect to Ollama at {base_url}. "
            "Install and start Ollama, then try again."
        ) from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Ollama at {base_url} returned an invalid model list."
        ) from exc

    models = payload.get("models") if isinstance(payload, dict) else None
    if not isinstance(models, list):
        raise RuntimeError(
            f"Ollama at {base_url} returned an invalid model list."
        )

    available_models = {
        model.get("name")
        for model in models
        if isinstance(model, dict) and isinstance(model.get("name"), str)
    }
    if model_name not in available_models:
        raise RuntimeError(
            f"Ollama model '{model_name}' is not installed. "
            f"Download it with: ollama pull {model_name}"
        )


def warm_up_ollama() -> None:
    """Load the model into RAM so the load overlaps with the Serper searches.

    An empty-prompt /api/generate request only loads the model. It uses the same
    num_ctx as the agents, otherwise Ollama would reload the model on first use.
    """
    model_name, base_url, context_length = get_ollama_config()
    body = json.dumps(
        {
            "model": model_name,
            "prompt": "",
            "stream": False,
            "keep_alive": "15m",
            "options": {"num_ctx": context_length},
        }
    ).encode("utf-8")
    try:
        req = Request(
            f"{base_url}/api/generate",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=120) as response:
            response.read()
    except Exception:
        pass  # warm-up is best effort; the real calls will load the model anyway


class _MemorySampler:
    """Sample system RAM in the background to report peak usage during a run."""

    def __init__(self, interval: float = 0.5):
        try:
            import psutil
            self._psutil = psutil
        except ImportError:
            self._psutil = None
        self._interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.baseline_mb = 0.0
        self.peak_mb = 0.0

    def _used_mb(self) -> float:
        return self._psutil.virtual_memory().used / (1024 * 1024)

    def start(self):
        if self._psutil is None:
            return
        self.baseline_mb = self.peak_mb = self._used_mb()

        def loop():
            while not self._stop.wait(self._interval):
                self.peak_mb = max(self.peak_mb, self._used_mb())

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        if self._psutil is None:
            return {}
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self.peak_mb = max(self.peak_mb, self._used_mb())
        return {
            "ram_baseline_mb": round(self.baseline_mb),
            "ram_peak_mb": round(self.peak_mb),
            "ram_delta_mb": round(self.peak_mb - self.baseline_mb),
        }


def validate_itinerary_output(report: str, trip: dict | None = None) -> str:
    """Ensure the generated output is a complete, relevant itinerary."""
    text = (report or "").strip()
    if len(text) < 350:
        raise RuntimeError(
            "The AI returned an incomplete itinerary. Please try generating again."
        )

    lowered = text.lower()
    invalid_markers = (
        "not a numerical problem",
        "can't provide a response in the format",
        "cannot provide a response in the format",
        "there's been a misunderstanding",
        "there has been a misunderstanding",
        "please provide your",
        "could you please provide",
        "tell me your destination",
        "i need more information",
        "to get started, please share",
    )
    if any(marker in lowered for marker in invalid_markers):
        raise RuntimeError(
            "The AI returned a conversational or off-format message instead of an itinerary."
        )

    if trip:
        dest = str(trip.get("destination", "")).strip().lower()
        dest_tokens = [tok for tok in dest.replace(",", " ").split() if len(tok) > 2]
        if dest_tokens and not any(tok in lowered for tok in dest_tokens):
            raise RuntimeError(
                f"The generated output did not reference destination '{trip.get('destination')}'."
            )

        days = int(trip.get("days", 1))
        if days >= 2 and "day 1" not in lowered and "day-wise" not in lowered:
            raise RuntimeError(
                "The generated output is missing a day-wise itinerary."
            )
        if days >= 2 and days <= 7 and f"day {days}" not in lowered:
            raise RuntimeError(
                f"The generated itinerary appears truncated before Day {days}."
            )

    required_topics = (
        ("transport", "train", "flight", "bus", "road", "travel"),
        ("accommodation", "hotel", "stay", "resort", "hostel"),
        ("budget", "cost", "expense", "total", "estimated"),
        ("tip", "packing", "weather", "advis"),
    )
    for topic_group in required_topics:
        if not any(kw in lowered for kw in topic_group):
            raise RuntimeError(
                "The generated output is missing required travel details (transport, stay, or budget)."
            )

    return text


def _build_retry_prompt(trip: dict, research_outputs: list[str]) -> str:
    """Build a direct, ReAct-free synthesis prompt using existing research."""
    dest_brief, stay_brief, exp_brief = research_outputs
    days = trip["days"]
    nights = max(days - 1, 0)
    return f"""Write a complete {days}-day travel itinerary in Markdown for the trip below.
Do NOT ask questions, do NOT mention formatting instructions, and begin immediately with "## Trip Overview".

Trip Details:
- Route: {trip['origin']} to {trip['destination']}
- Dates: {trip['start_date']} to {trip['end_date']} ({days} days, {nights} nights)
- Travelers: {trip['travelers']}
- Total Group Budget: {trip['budget']} {trip['currency']}
- Travel Style: {trip['style']}
- Accommodation Preference: {trip.get('accommodation_pref', 'Balanced stay')}
- Food Preference: {trip.get('food_pref', 'Local cuisine')}
- Interests: {trip.get('activities', trip['interests'])}

Research from Specialist Agents:
[Destination & Logistics]
{dest_brief}

[Transport & Accommodation]
{stay_brief}

[Experiences & Food]
{exp_brief}

Required Markdown Sections:
## Trip Overview
## Destination Highlights
## Day-wise Itinerary
(Provide Day 1 through Day {days} with Morning, Afternoon, Evening activities, meals, and daily cost in {trip['currency']}.)
## Transportation Details
## Accommodation Recommendations
## Local Experiences and Activities
## Food Recommendations
## Estimated Budget Breakdown
(Include a table in {trip['currency']} with Transport, Accommodation, Food, Activities, Local Transit, Total, and Remaining/Overage.)
## Important Travel Tips"""


def run_trip_planner(trip, progress_callback=None):
    """
    Execute the four-agent travel planning pipeline.
    Returns (final_report, metrics).
    """
    overall_start = time.perf_counter()
    check_ollama()
    reset_llm_stats()
    memory = _MemorySampler()
    memory.start()

    try:
        return _run_pipeline(trip, progress_callback, overall_start, memory)
    finally:
        memory.stop()


def _run_pipeline(trip, progress_callback, overall_start, memory):
    # Create one tracked search tool shared by the three research agents.
    init_start = time.perf_counter()
    search_tool = get_search_tool()
    searches_start_calls = (search_tool.api_calls, search_tool.cache_hits)

    # Create agents
    agents = create_agents(search_tool=search_tool)
    init_seconds = round(time.perf_counter() - init_start, 2)

    # The three research tasks are independent (each has its own search results),
    # so they can run concurrently. Ollama queues requests if it only serves one
    # at a time, so this is safe on 8 GB; set TRIP_PARALLEL_RESEARCH=false to
    # force strictly sequential execution.
    parallel_research = os.getenv("TRIP_PARALLEL_RESEARCH", "true").strip().lower() == "true"

    stage_messages = [
        "Researching destinations...",
        "Finding transportation options...",
        "Exploring local experiences...",
        "Preparing your itinerary...",
    ]
    agent_names = [
        "Destination & Logistics Researcher",
        "Flight & Accommodation Specialist",
        "Local Experiences & Food Curator",
        "Lead Itinerary & Budget Planner",
    ]
    role_to_stage = {
        "Destination and Logistics Researcher": 0,
        "Flight and Accommodation Specialist": 1,
        "Local Experiences and Food Curator": 2,
        "Lead Itinerary and Budget Planner": 3,
    }

    completed = 0
    stage_start = time.perf_counter()
    stage_timings: list[tuple[str, float]] = []
    timing_lock = threading.Lock()
    # Streamlit widgets may only be updated from the thread that runs the script.
    # Async research tasks finish on CrewAI worker threads, so UI updates are only
    # made when the callback fires on this (the calling) thread.
    caller_thread = threading.current_thread()

    if progress_callback:
        progress_callback(0, agent_names[0], stage_messages[0])

    # Load the model while the searches run (hides the cold-start load time).
    warmup_thread = threading.Thread(target=warm_up_ollama, daemon=True)
    warmup_thread.start()

    # Pre-fetch targeted Serper research (disk-backed 24h cache)
    dest = trip["destination"]
    origin = trip["origin"]
    stay_pref = trip.get("accommodation_pref", "hotel")
    food_pref = trip.get("food_pref", "local food")
    month_year = trip["start_date"][:7]

    search_queries = {
        "destination": f"{dest} weather attractions local transport {month_year}",
        "accommodation": f"{origin} to {dest} train bus flight {stay_pref} price",
        "experience": f"{dest} top things to do {food_pref} restaurants",
    }
    search_start = time.perf_counter()
    search_context = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            key: pool.submit(search_tool._run, search_query=query)
            for key, query in search_queries.items()
        }
        for key, future in futures.items():
            try:
                search_context[key] = future.result()
            except Exception:
                search_context[key] = None
    search_wall_seconds = round(time.perf_counter() - search_start, 2)

    # Make sure the model is resident before the agents start timing their stages.
    warmup_thread.join(timeout=120)

    def task_completed(task_output):
        nonlocal completed, stage_start
        with timing_lock:
            now = time.perf_counter()
            role = getattr(task_output, "agent", None)
            stage = role_to_stage.get(role, min(completed, 3))
            # Sequential mode: time since previous stage ended. Parallel mode:
            # time since the research phase started (stages overlap).
            stage_timings.append((agent_names[stage], round(now - stage_start, 2)))
            if not parallel_research:
                stage_start = now

            completed += 1
            done = completed
        if progress_callback and threading.current_thread() is caller_thread:
            if done < 4:
                next_stage = 3 if (parallel_research and done == 3) else min(done, 3)
                progress_callback(done, agent_names[next_stage], stage_messages[next_stage])
            else:
                progress_callback(4, agent_names[3], "Finalizing your itinerary...")

    # Create tasks
    tasks = create_tasks(
        agents=agents,
        trip=trip,
        search_context=search_context,
        parallel_research=parallel_research,
    )

    # Create sequential crew (research tasks run async when parallel_research is on;
    # the planner task always waits for all three research outputs via its context).
    crew = Crew(
        agents=list(agents),
        tasks=tasks,
        process=Process.sequential,
        verbose=os.getenv("CREW_VERBOSE", "false").lower() == "true",
        task_callback=task_completed,
    )

    stage_start = time.perf_counter()
    kickoff_start = stage_start

    # Execute the pipeline
    try:
        result = crew.kickoff()
    except Exception as exc:
        if search_tool.last_error:
            raise SerperAPIError(
                f"{search_tool.last_error}. Check your internet connection, "
                "Serper API key, and account usage limits. The crew also "
                f"stopped with {type(exc).__name__}."
            ) from exc
        raise
    crew_seconds = round(time.perf_counter() - kickoff_start, 2)

    if search_tool.last_error:
        raise SerperAPIError(
            f"{search_tool.last_error}. Check your internet connection, "
            "Serper API key, and account usage limits."
        )

    # Validate final Markdown; if invalid, perform one controlled retry of ONLY the planner step
    retried = False
    format_start = time.perf_counter()
    try:
        final_report = validate_itinerary_output(result.raw, trip)
    except RuntimeError:
        retried = True
        if progress_callback:
            progress_callback(3, agent_names[3], "Refining final itinerary format...")
        retry_start = time.perf_counter()
        research_outputs = [
            (t.output.raw if getattr(t, "output", None) and getattr(t.output, "raw", None) else "")
            for t in tasks[:3]
        ]
        retry_prompt = _build_retry_prompt(trip, research_outputs)
        planner_llm = agents[3].llm
        corrected_raw = planner_llm.call(retry_prompt)
        stage_timings.append(("Lead Planner Controlled Retry", round(time.perf_counter() - retry_start, 2)))
        final_report = validate_itinerary_output(str(corrected_raw), trip)
    format_seconds = round(time.perf_counter() - format_start, 2)

    total_seconds = round(time.perf_counter() - overall_start, 2)
    metrics = {
        "total_seconds": total_seconds,
        "init_seconds": init_seconds,
        "search_wall_seconds": search_wall_seconds,
        "crew_seconds": crew_seconds,
        "format_seconds": format_seconds,
        "stage_timings": stage_timings,
        "parallel_research": parallel_research,
        "llm_calls": LLM_STATS["calls"],
        "llm_seconds_summed": round(LLM_STATS["seconds"], 2),
        "serper_calls": search_tool.api_calls - searches_start_calls[0],
        "serper_cache_hits": search_tool.cache_hits - searches_start_calls[1],
        "serper_seconds": round(search_tool.search_seconds, 2),
        "retried": retried,
    }
    metrics.update(memory.stop())

    return final_report, metrics