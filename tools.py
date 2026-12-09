import json
import os
import threading
import time
from pathlib import Path
from typing import Any

import requests
from dotenv import load_dotenv
from crewai_tools import SerperDevTool

load_dotenv(Path(__file__).resolve().with_name(".env"), override=True)

try:
    _CACHE_TTL_SECONDS = int(float(os.getenv("SERPER_CACHE_TTL_HOURS", "24")) * 3600)
except ValueError:
    _CACHE_TTL_SECONDS = 24 * 60 * 60  # 24 hours

# The cache is persisted to disk. The old in-memory-only dict was lost whenever
# Streamlit restarted or re-imported modules, which is why repeat searches never hit.
_CACHE_FILE = Path(__file__).resolve().with_name(".serper_cache.json")
_SERPER_CACHE: dict[str, tuple[float, dict]] = {}  # key -> (unix_timestamp, raw_result)
_CACHE_LOCK = threading.Lock()
_CACHE_LOADED = False


def _cache_key(search_type: str, query: str) -> str:
    return f"{search_type}|{' '.join(query.lower().split())}"


def _load_disk_cache() -> None:
    """Load the persisted cache once per process (caller must hold _CACHE_LOCK)."""
    global _CACHE_LOADED
    if _CACHE_LOADED:
        return
    _CACHE_LOADED = True
    try:
        data = json.loads(_CACHE_FILE.read_text(encoding="utf-8"))
        now = time.time()
        for key, entry in data.items():
            ts, result = entry
            if now - ts < _CACHE_TTL_SECONDS and isinstance(result, dict):
                _SERPER_CACHE[key] = (ts, result)
    except (OSError, ValueError, TypeError):
        pass  # missing or corrupt cache file: start empty


def _save_disk_cache() -> None:
    """Atomically persist the cache (caller must hold _CACHE_LOCK)."""
    try:
        tmp = _CACHE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(_SERPER_CACHE), encoding="utf-8")
        os.replace(tmp, _CACHE_FILE)
    except OSError:
        pass  # caching is best effort


class SerperAPIError(RuntimeError):
    """Raised when Serper configuration or web search is unavailable."""


class TrackingSerperDevTool(SerperDevTool):
    last_error: str | None = None
    n_results: int = 3
    api_calls: int = 0
    cache_hits: int = 0
    search_seconds: float = 0.0

    def _make_api_request(self, search_query: str, search_type: str):
        cache_key = _cache_key(search_type, search_query)
        now = time.time()

        with _CACHE_LOCK:
            _load_disk_cache()
            cached = _SERPER_CACHE.get(cache_key)
            if cached is not None:
                cached_at, cached_result = cached
                if now - cached_at < _CACHE_TTL_SECONDS:
                    self.last_error = None
                    self.cache_hits += 1
                    return cached_result
                _SERPER_CACHE.pop(cache_key, None)
            self.api_calls += 1

        req_start = time.perf_counter()

        try:
            result = super()._make_api_request(search_query, search_type)
        except (
            requests.exceptions.RequestException,
            json.JSONDecodeError,
            ValueError,
        ) as exc:
            if (
                isinstance(exc, requests.exceptions.HTTPError)
                and exc.response is not None
            ):
                status_code = exc.response.status_code
                if status_code == 429:
                    self.last_error = "Serper rate limit reached (HTTP 429)"
                else:
                    self.last_error = f"Serper returned HTTP {status_code}"
            else:
                self.last_error = f"Serper request failed ({type(exc).__name__})"
            raise
        finally:
            with _CACHE_LOCK:
                self.search_seconds += time.perf_counter() - req_start

        self.last_error = None
        if isinstance(result, dict):
            with _CACHE_LOCK:
                _SERPER_CACHE[cache_key] = (now, result)
                _save_disk_cache()
        return result

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        """Execute search and return compact results to reduce LLM prompt tokens."""
        search_query: str | None = kwargs.get("search_query") or kwargs.get("query")
        search_type: str = kwargs.get("search_type", self.search_type)

        if not search_query:
            raise ValueError("search_query is required")

        raw = self._make_api_request(search_query, search_type)
        compact: dict[str, Any] = {"query": search_query, "results": []}

        answer_box = raw.get("answerBox") if isinstance(raw, dict) else None
        if isinstance(answer_box, dict):
            snippet = answer_box.get("answer") or answer_box.get("snippet")
            if snippet:
                compact["answer"] = str(snippet)[:220]

        organic = raw.get("organic", []) if isinstance(raw, dict) else []
        for item in organic[: self.n_results]:
            if not isinstance(item, dict):
                continue
            compact["results"].append(
                {
                    "title": str(item.get("title", ""))[:100],
                    "snippet": str(item.get("snippet", ""))[:220],
                    "link": str(item.get("link", "")),
                }
            )

        return compact


def get_search_tool():
    """
    Initialize Serper web search.

    Only the first three research agents
    will receive this tool.
    """
    api_key = os.getenv("SERPER_API_KEY")

    if not api_key:
        raise SerperAPIError(
            "SERPER_API_KEY is missing. "
            "Add your Serper API key to the .env file; "
            "Ollama does not provide web search."
        )

    return TrackingSerperDevTool()
