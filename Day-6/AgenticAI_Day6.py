"""
Day 6: Multi-Agent Orchestration & Intent Routing with LangGraph
Travel Booking Assistant: StateGraph Architecture, Intent-Based Routing,
Specialized FAQ & Booking Agents, Business Tools, and State Streaming.

Set GROQ_API_KEY in a .env file before running.
"""

import os
import json
import getpass
from pathlib import Path
from typing import Optional, Literal, TypedDict, Dict, Any, List
from datetime import datetime

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# Groq API setup
# ---------------------------------------------------------------------------
if not os.getenv("GROQ_API_KEY"):
    try:
        from google.colab import userdata
        os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
    except Exception:
        api_key = getpass.getpass("Enter your Groq API key: ").strip()
        if api_key:
            os.environ["GROQ_API_KEY"] = api_key

if not os.getenv("GROQ_API_KEY"):
    raise EnvironmentError(
        "GROQ_API_KEY is missing. Add it to a .env file or enter it when prompted."
    )

try:
    from langchain_groq import ChatGroq
    from langchain.tools import tool
    from langchain.agents import create_agent
    from langgraph.graph import StateGraph, START, END
except ImportError as exc:
    raise ImportError(
        "Install dependencies with: pip install -r requirements.txt"
    ) from exc

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.2,
    max_retries=3,
)

# ---------------------------------------------------------------------------
# Travel information and local booking-request storage
# ---------------------------------------------------------------------------
DESTINATIONS: Dict[str, Dict[str, Any]] = {
    "goa": {
        "description": "Beaches, water sports, nightlife and coastal sightseeing.",
        "best_season": "November to February",
        "sample_package_price": 8500,
        "currency": "INR",
    },
    "hyderabad": {
        "description": "Historic forts, museums, food experiences and city tours.",
        "best_season": "October to February",
        "sample_package_price": 5000,
        "currency": "INR",
    },
    "jaipur": {
        "description": "Forts, palaces, local markets and cultural experiences.",
        "best_season": "October to March",
        "sample_package_price": 9000,
        "currency": "INR",
    },
    "kerala": {
        "description": "Backwaters, hill stations, beaches and nature experiences.",
        "best_season": "September to March",
        "sample_package_price": 12000,
        "currency": "INR",
    },
    "manali": {
        "description": "Mountain scenery, adventure activities and snow experiences.",
        "best_season": "March to June; December to February for snow",
        "sample_package_price": 14000,
        "currency": "INR",
    },
}

BOOKINGS_FILE = Path(__file__).with_name("booking_requests.json")


def load_booking_requests() -> List[Dict[str, Any]]:
    """Read saved booking requests from the local JSON file."""
    if not BOOKINGS_FILE.exists():
        return []
    try:
        with BOOKINGS_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_booking_requests(records: List[Dict[str, Any]]) -> None:
    """Write booking requests to the local JSON file."""
    with BOOKINGS_FILE.open("w", encoding="utf-8") as file:
        json.dump(records, file, indent=2, ensure_ascii=False)


@tool
def search_destination(destination: str) -> str:
    """Get available destination information, highlights and best travel season."""
    key = destination.lower().strip()
    info = DESTINATIONS.get(key)
    if not info:
        available = ", ".join(name.title() for name in DESTINATIONS)
        return (
            f"Information for {destination} is not in the practice dataset. "
            f"Available sample destinations: {available}."
        )
    return (
        f"Destination: {destination.title()}\n"
        f"Highlights: {info['description']}\n"
        f"Best travel season: {info['best_season']}\n"
        "This is sample practice information; verify current conditions before travel."
    )


@tool
def get_package_price(destination: str, travellers: int = 1) -> str:
    """Estimate the sample package price for a destination and number of travellers."""
    if travellers < 1:
        return "The number of travellers must be at least 1."
    key = destination.lower().strip()
    info = DESTINATIONS.get(key)
    if not info:
        return "No sample package price is configured for that destination."
    total = info["sample_package_price"] * travellers
    return (
        f"Sample base estimate for {travellers} traveller(s) to {destination.title()}: "
        f"INR {total:,.2f}. This is a practice estimate, not a live quote. "
        "Confirm transport, accommodation, taxes and final pricing before booking."
    )


@tool
def find_booking_request(search_text: str) -> str:
    """Find a saved practice booking request by booking ID, traveller name or destination."""
    query = search_text.lower().strip()
    if not query:
        return "Please provide a booking ID, traveller name or destination."
    matches = [
        item for item in load_booking_requests()
        if query in str(item.get("booking_id", "")).lower()
        or query in str(item.get("traveller_name", "")).lower()
        or query in str(item.get("destination", "")).lower()
    ]
    return json.dumps(matches[:10], indent=2) if matches else "No matching booking request found."


@tool
def save_booking_request(
    booking_id: str,
    traveller_name: str,
    destination: str,
    travel_date: str,
    return_date: str,
    travellers: int,
    budget_inr: float,
    special_requests: str = "",
) -> str:
    """
    Save a booking request only after the traveller has confirmed all required details
    and the estimated budget. This creates a practice request, not a real reservation.
    """
    if not booking_id.strip() or not traveller_name.strip() or not destination.strip():
        return "Booking not saved: booking ID, traveller name and destination are required."
    if travellers < 1 or budget_inr < 0:
        return "Booking not saved: travellers must be at least 1 and budget cannot be negative."

    record = {
        "booking_id": booking_id.strip(),
        "traveller_name": traveller_name.strip(),
        "destination": destination.strip(),
        "travel_date": travel_date.strip(),
        "return_date": return_date.strip(),
        "travellers": travellers,
        "budget_inr": budget_inr,
        "special_requests": special_requests.strip(),
        "status": "Request Received",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }

    records = load_booking_requests()
    if any(item.get("booking_id") == record["booking_id"] for item in records):
        return f"Booking ID {booking_id} already exists. Please use a unique ID."
    records.append(record)
    try:
        save_booking_requests(records)
        return (
            f"Practice booking request {booking_id} saved successfully. "
            "This is not a confirmed airline, hotel or tour reservation."
        )
    except OSError as exc:
        return f"Booking request could not be saved: {exc}"


# ---------------------------------------------------------------------------
# Intent schema and LangGraph state
# ---------------------------------------------------------------------------
class Intent(BaseModel):
    intent: Literal["booking", "faq", "other"] = Field(
        description=(
            "booking = user wants to plan, request or discuss a trip booking; "
            "faq = asks about destinations, sample package prices or an existing request; "
            "other = greeting, thanks or unrelated message"
        )
    )


class TravelState(TypedDict):
    message: str
    intent: str
    reply: str


try:
    classifier = llm.with_structured_output(Intent)
except Exception:
    classifier = None


# ---------------------------------------------------------------------------
# Specialized sub-agents
# ---------------------------------------------------------------------------
FAQ_PROMPT = """You are the FAQ travel assistant for Travel Booking Assistant.
Use search_destination for destination details, get_package_price for configured
sample estimates, and find_booking_request only when a booking lookup is requested.
Never invent destinations, prices, availability, opening hours or live travel policies.
Clearly state that prices are sample estimates, not live quotes.
If information is unavailable, say it must be verified with the travel provider.
Be concise and friendly. Reply in English or Telugu according to the user's language."""

BOOKING_PROMPT = """You are the trip-planning and booking-request assistant for Travel Booking Assistant.
Use search_destination to explain destination options and get_package_price to calculate
sample estimates. Collect traveller name, destination, departure date, return date,
number of travellers, budget and special requests. Ask for missing information one
question at a time. Never guess names, dates, traveller counts or budgets.
Show the collected details and sample estimate, then ask the user to confirm.
Do not call save_booking_request until the user explicitly confirms all required details.
A saved request is only a practice request, NOT a real flight, hotel or tour reservation.
Be concise and friendly. Reply in English or Telugu according to the user's language."""

faq_agent = create_agent(
    model=llm,
    tools=[search_destination, get_package_price, find_booking_request],
    system_prompt=FAQ_PROMPT,
)

booking_agent = create_agent(
    model=llm,
    tools=[
        search_destination,
        get_package_price,
        find_booking_request,
        save_booking_request,
    ],
    system_prompt=BOOKING_PROMPT,
)


# ---------------------------------------------------------------------------
# Graph nodes and intent routing
# ---------------------------------------------------------------------------
def classify_node(state: TravelState) -> Dict[str, str]:
    """Classify the user's message as booking, FAQ or other."""
    message = state["message"].strip()
    lower_message = message.lower()

    other_phrases = [
        "hello", "hi", "hey", "good morning", "good afternoon",
        "good evening", "thanks", "thank you", "bye", "goodbye",
    ]
    booking_phrases = [
        "book a trip", "book trip", "book a ticket", "book tickets",
        "plan a trip", "plan my trip", "i want to travel",
        "i want to visit", "make a booking", "reserve a hotel",
        "travel booking", "create a booking",
    ]

    if any(phrase in lower_message for phrase in other_phrases):
        intent = "other"
    elif any(phrase in lower_message for phrase in booking_phrases):
        intent = "booking"
    elif classifier is not None:
        try:
            result = classifier.invoke(message)
            intent = result.intent
        except Exception:
            intent = "faq"
    else:
        intent = "faq"

    validated = Intent(intent=intent)
    return {"intent": validated.intent}


def ask_agent(agent, message: str) -> str:
    """Invoke a specialized agent and return its final text response."""
    result = agent.invoke({"messages": [{"role": "user", "content": message}]})
    content = result["messages"][-1].content
    if isinstance(content, list):
        return "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def faq_node(state: TravelState) -> Dict[str, str]:
    return {"reply": ask_agent(faq_agent, state["message"])}


def booking_node(state: TravelState) -> Dict[str, str]:
    return {"reply": ask_agent(booking_agent, state["message"])}


def other_node(state: TravelState) -> Dict[str, str]:
    return {
        "reply": (
            "Welcome to Travel Booking Assistant! I can help you explore destinations, "
            "check sample package prices and prepare a travel booking request. "
            "Where would you like to travel?"
        )
    }


def route_by_intent(state: TravelState) -> str:
    return state["intent"]


# ---------------------------------------------------------------------------
# StateGraph construction and compilation
# ---------------------------------------------------------------------------
builder = StateGraph(TravelState)

builder.add_node("classify", classify_node)
builder.add_node("faq", faq_node)
builder.add_node("booking", booking_node)
builder.add_node("other", other_node)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify",
    route_by_intent,
    {
        "faq": "faq",
        "booking": "booking",
        "other": "other",
    },
)

builder.add_edge("faq", END)
builder.add_edge("booking", END)
builder.add_edge("other", END)

graph = builder.compile()


# ---------------------------------------------------------------------------
# Execution and test suite
# ---------------------------------------------------------------------------
def run_message(message: str, show_stream: bool = True) -> Dict[str, str]:
    """Run one message, optionally displaying LangGraph node updates."""
    initial_state: TravelState = {
        "message": message,
        "intent": "",
        "reply": "",
    }

    if show_stream:
        print("\n--- STREAMED NODE UPDATES ---")
        for update in graph.stream(initial_state, stream_mode="updates"):
            print(update)

    return graph.invoke(initial_state)


if __name__ == "__main__":
    print("=" * 65)
    print("DAY 6: TRAVEL BOOKING MULTI-AGENT WORKFLOW")
    print("LangGraph StateGraph compiled successfully")
    print("=" * 65)

    test_messages = [
        "What are the highlights of Goa?",
        "I want to plan a trip to Kerala for two travellers.",
        "Hello, good morning!",
    ]

    for message in test_messages:
        print("\n" + "=" * 65)
        print("TRAVELLER:", message)
        result = run_message(message, show_stream=True)
        print("\n--- FINAL RESULT ---")
        print("Intent:", result["intent"])
        print("Reply:", result["reply"])

    extra_tests = [
        "What is the sample package price for Manali for 3 travellers?",
        "I want to book a trip to Jaipur.",
        "Thanks, bye!",
    ]

    print("\n" + "=" * 65)
    print("DAY 6: EXTRA INTENT ROUTING EVALUATION")
    print("=" * 65)

    for message in extra_tests:
        result = run_message(message, show_stream=False)
        print("\nTraveller:", message)
        print("Intent:", result["intent"])
        print("Reply:", result["reply"])
