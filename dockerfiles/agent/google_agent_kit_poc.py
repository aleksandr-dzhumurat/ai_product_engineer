# --- AI Travel Assistant Agent with Google Places API Integration ---
# Rewritten with PydanticAI (https://ai.pydantic.dev/) running on Groq:
# https://ai.pydantic.dev/models/groq/
#
# The agent talks to Groq via GroqProvider/GroqModel; GROQ_API_KEY and
# optional TRAVEL_AGENT_MODEL / GROQ_BASE_URL overrides are read from the repo .env.
# Google Places access stays in plain Python tool functions, which
# PydanticAI exposes to the model automatically.

import asyncio
import os
import sys
from pathlib import Path
from typing import Any

import backoff
from dotenv import load_dotenv

# Load this agent's .env regardless of the current working directory, and fallback to repo root .env.
load_dotenv(Path(__file__).resolve().parent / ".env")
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

from geocoding_api import GooglePlaceApi
from pydantic_ai import Agent
from pydantic_ai.agent import InstrumentationSettings
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.models.groq import GroqModel
from pydantic_ai.providers.groq import GroqProvider

# Initialize Langfuse tracing if credentials are present
langfuse_client = None
if os.environ.get("LANGFUSE_PUBLIC_KEY") and os.environ.get("LANGFUSE_SECRET_KEY"):
    from langfuse import get_client

    langfuse_client = get_client()
    Agent.instrument_all(InstrumentationSettings(include_content=True, version=1))
    print("[SYSTEM] Langfuse tracing enabled.")

# --- Configuration ---
DEFAULT_BASE_URL = "https://api.groq.com"
# Deliberately not sharing GROQ_MODEL with dummy_agent.py: this script needs real
# tool calling, and gpt-oss is tuned for that. qwen/qwen3.8-27b (picked for
# dummy_agent.py to avoid its JSON-wrapped replies) loops on redundant tool calls
# here and quickly hits Groq's per-minute token rate limit.
MODEL_NAME = os.environ.get("TRAVEL_AGENT_MODEL", "openai/gpt-oss-20b")

api_key = os.environ.get("GROQ_API_KEY")
if not api_key:
    raise ValueError("GROQ_API_KEY environment variable is required")

TRAVEL_INSTRUCTION = """
You are a World-Class AI Travel Planner specializing in finding places, calculating routes,
and providing travel recommendations using Google Places and Maps services.

Your capabilities include:
- Finding coordinates for any location worldwide using the get_coordinates tool
- Searching for restaurants, hotels, attractions near specific locations using the search_places tool
- Providing detailed place information including addresses and clickable Google Maps links

Always use your tools to find the most accurate and up-to-date information.
When a user asks about places or locations, use the appropriate tools to get real data.
Always provide specific, actionable travel advice with maps links.
"""

# --- Tools (PydanticAI turns these plain functions into model tools) ---

# Initialize GooglePlaceApi globally
places_api = GooglePlaceApi()

def get_coordinates(address: str) -> dict[str, Any]:
    """
    Get coordinates for a specific address or location.

    Args:
        address: Address or location name to geocode (e.g., "Paris, France")

    Returns:
        Dictionary with coordinates and shareable Google Maps link
    """
    try:
        coords = places_api.find_place(address)
        lat, lng = coords.split(',')
        maps_link = places_api.shareble_link(lat, lng)

        return {
            "address": address,
            "coordinates": coords,
            "latitude": float(lat),
            "longitude": float(lng),
            "maps_link": maps_link,
            "status": "success"
        }

    except Exception as e:
        return {
            "error": f"Failed to geocode address: {e!s}",
            "address": address,
            "status": "error"
        }

def search_places(query: str, location: str) -> dict[str, Any]:
    """
    Search for places using Google Places API.

    Args:
        query: What to search for (e.g., "restaurants", "hotels", "tourist attractions")
        location: Location to search near (e.g., "Limassol, Cyprus")

    Returns:
        Dictionary with search results including names, addresses, and maps links
    """
    try:
        coords = places_api.find_place(location)
        print(f"[TOOL] Found coordinates for {location}: {coords}")
        results = places_api.api_request(query, coords)
        response = {
            "query": query,
            "location": location,
            "coordinates": coords,
            "results_count": len(results),
            "places": [],
            "status": "success"
        }
        for place in results[:5]:  # Limit to top 5 results
            place_info = {
                "name": place.get('name', 'Unknown'),
                "address": place.get('formatted_address', 'No address available'),
                "place_id": place.get('place_id', ''),
            }
            if place.get('geometry') and place['geometry'].get('location'):
                place_lat = place['geometry']['location']['lat']
                place_lng = place['geometry']['location']['lng']
                place_info["maps_link"] = places_api.shareble_link(place_lat, place_lng)
                place_info["coordinates"] = f"{place_lat},{place_lng}"
            elif coords:
                lat, lng = coords.split(',')
                place_info["maps_link"] = places_api.shareble_link(lat, lng)
                place_info["coordinates"] = coords
            response["places"].append(place_info)
        return response

    except Exception as e:
        return {
            "error": f"Failed to search places: {e!s}",
            "query": query,
            "location": location,
            "status": "error"
        }

# --- Agent ---

# Groq's per-minute/per-day rate limits (429) and transient 5xx errors are worth
# retrying; auth/bad-request errors (400/401/403/404) are not.
_RETRYABLE_HTTP_STATUS = {429, 500, 502, 503, 504}


def _giveup_on_model_error(e: Exception) -> bool:
    if isinstance(e, ModelHTTPError):
        return e.status_code not in _RETRYABLE_HTTP_STATUS
    return False  # ModelAPIError (connection errors) are always retried


def _log_backoff(details: dict) -> None:
    exc = details["exception"]
    print(
        f"[SYSTEM] {type(exc).__name__} (attempt {details['tries']}): "
        f"retrying in {details['wait']:.1f}s..."
    )


def _log_giveup(details: dict) -> None:
    exc = details["exception"]
    print(f"[SYSTEM] Giving up after {details['tries']} attempts: {exc}")


@backoff.on_exception(
    backoff.expo,
    (ModelHTTPError, ModelAPIError),
    max_tries=5,
    max_time=120,
    giveup=_giveup_on_model_error,
    on_backoff=_log_backoff,
    on_giveup=_log_giveup,
)
async def run_agent_with_retry(agent: Agent, user_query_text: str):
    return await agent.run(user_query_text)


def create_travel_agent() -> Agent:
    """Create the travel agent with Google Places API tools on Groq."""
    base_url = os.environ.get("GROQ_BASE_URL", DEFAULT_BASE_URL)
    provider = GroqProvider(api_key=api_key, base_url=base_url)
    model = GroqModel(MODEL_NAME, provider=provider)
    return Agent(
        model,
        instructions=TRAVEL_INSTRUCTION,
        tools=[get_coordinates, search_places],
    )

async def main():
    """Main execution function"""

    print("--- AI Travel Assistant Agent with Google Places API ---")
    print(f"Agent: TravelPlannerAgent using {MODEL_NAME} via Groq (PydanticAI)")
    print("Tools: get_coordinates, search_places (Google Places API)")
    print("-" * 60)

    try:
        agent = create_travel_agent()
        user_query_text = "I'm planning a trip to Paphos, Cyprus. Can you help me find good restaurants and tourist attractions there? Please provide Google Maps links for each place."
        print(f"[USER] {user_query_text}")

        print("\n[AGENT] Processing your request using Google Places tools...")
        print("-" * 60)
        if langfuse_client is not None:
            # PydanticAI's own auto-instrumentation names every trace "agent run"
            # with no user_id, which is why the Langfuse dashboard showed
            # "Unknown"/"agent run" trace names and Users=0. Wrapping the run in a
            # named root span + propagate_attributes fixes both.
            from langfuse import propagate_attributes

            with langfuse_client.start_as_current_observation(
                name="travel_planner_agent", as_type="agent", input=user_query_text
            ) as span:
                with propagate_attributes(user_id="cli-demo-user", trace_name="travel_planner_agent"):
                    result = await run_agent_with_retry(agent, user_query_text)
                span.update(output=result.output)
        else:
            result = await run_agent_with_retry(agent, user_query_text)
        print(f"[AGENT RESPONSE] {result.output}")
        usage = result.usage
        print(f"[SYSTEM] Token usage: requests={usage.requests} total={usage.total_tokens}")

    except Exception as e:
        print(f"[ERROR] Failed to run agent: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if langfuse_client:
            print("[SYSTEM] Flushing Langfuse traces...")
            langfuse_client.flush()

    print("\n" + "-" * 60)
    print("[SYSTEM] Agent run finished.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print(
            f"\nAn error occurred during execution. Error: {e}",
            file=sys.stderr,
        )
        sys.exit(1)
