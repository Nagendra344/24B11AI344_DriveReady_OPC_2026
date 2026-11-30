"""
Day 5: Retrieval-Augmented Generation (RAG), ChromaDB & Thread-Isolated Agents
TravelMate Booking Assistant: Vector Embeddings, Travel Knowledge Retrieval,
LangChain Tools, and LangGraph State Checkpointing.

Run in Google Colab for Google Sheets storage, or locally for in-memory practice storage.
"""

import os
import getpass
from datetime import datetime
from typing import Any, Dict, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Groq API setup
# ---------------------------------------------------------------------------
if not os.environ.get("GROQ_API_KEY"):
    try:
        from google.colab import userdata
        key = userdata.get("GROQ_API_KEY")
        if key:
            os.environ["GROQ_API_KEY"] = key
    except Exception:
        key = getpass.getpass("Enter your Groq API key: ")
        if key:
            os.environ["GROQ_API_KEY"] = key

if not os.environ.get("GROQ_API_KEY"):
    raise RuntimeError(
        "GROQ_API_KEY is missing. Add it to Colab Secrets or your .env file."
    )

try:
    from langchain_groq import ChatGroq
    from langchain.tools import tool
    from langchain.agents import create_agent
    from langchain_core.documents import Document
    from langgraph.checkpoint.memory import InMemorySaver
except ImportError as exc:
    raise ImportError(
        "Install dependencies first: pip install -r requirements.txt"
    ) from exc

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.2,
    max_retries=3,
)

# ---------------------------------------------------------------------------
# 2. Booking storage: Google Sheets in Colab, local memory otherwise
# ---------------------------------------------------------------------------
worksheets: Dict[str, Any] = {}


class LocalWorksheetFallback:
    """Small in-memory worksheet with the gspread methods used in this task."""

    def __init__(self, title: str, headers: List[str]):
        self.title = title
        self.data: List[List[Any]] = [headers]

    def get_all_records(self) -> List[Dict[str, Any]]:
        headers = self.data[0]
        return [dict(zip(headers, row)) for row in self.data[1:]]

    def get_all_values(self) -> List[List[Any]]:
        return self.data

    def append_row(self, row: List[Any]):
        self.data.append(row)


def init_storage():
    """Connect to Google Sheets when running in Colab; otherwise use memory."""
    global worksheets

    headers_map = {
        "customers": [
            "customer_id", "name", "phone", "email", "created_at"
        ],
        "bookings": [
            "booking_id", "customer_id", "destination", "travel_date",
            "return_date", "travellers", "package_price", "advance_paid",
            "status", "special_requests", "created_at"
        ],
        "package_prices": [
            "destination", "price_per_person", "currency", "updated_at"
        ],
    }

    try:
        from google.colab import auth
        from google.auth import default
        import gspread

        auth.authenticate_user()
        credentials, _ = default()
        client = gspread.authorize(credentials)

        spreadsheet_name = "TravelMate Day5 Practice"
        try:
            spreadsheet = client.open(spreadsheet_name)
        except gspread.SpreadsheetNotFound:
            spreadsheet = client.create(spreadsheet_name)

        existing_titles = [ws.title for ws in spreadsheet.worksheets()]
        for title, headers in headers_map.items():
            if title in existing_titles:
                worksheet = spreadsheet.worksheet(title)
                if not worksheet.get_all_values():
                    worksheet.append_row(headers)
            else:
                worksheet = spreadsheet.add_worksheet(
                    title=title, rows=1000, cols=len(headers)
                )
                worksheet.append_row(headers)
            worksheets[title] = worksheet

        if len(worksheets["package_prices"].get_all_values()) < 2:
            for row in [
                ["Goa", 8500, "INR", ""],
                ["Ooty", 7200, "INR", ""],
                ["Jaipur", 11500, "INR", ""],
                ["Kerala", 14500, "INR", ""],
            ]:
                worksheets["package_prices"].append_row(row)

        print(f"Connected to Google Sheets: {spreadsheet.url}")

    except Exception as exc:
        print(f"Google Sheets unavailable ({exc}). Using local in-memory storage.")
        for title, headers in headers_map.items():
            worksheets[title] = LocalWorksheetFallback(title, headers)

        worksheets["customers"].append_row([
            "C001", "Ravi Kumar", "9876543210", "ravi@example.com", "2026-11-30"
        ])
        worksheets["customers"].append_row([
            "C002", "Suresh", "9123456780", "suresh@example.com", "2026-11-30"
        ])
        for row in [
            ["Goa", 8500, "INR", ""],
            ["Ooty", 7200, "INR", ""],
            ["Jaipur", 11500, "INR", ""],
            ["Kerala", 14500, "INR", ""],
        ]:
            worksheets["package_prices"].append_row(row)


init_storage()

# ---------------------------------------------------------------------------
# 3. Booking schema and business tools
# ---------------------------------------------------------------------------
class TravelBooking(BaseModel):
    booking_id: str = Field(min_length=1, description="Unique booking ID")
    customer_id: str = Field(min_length=1, description="Existing customer ID")
    destination: str = Field(min_length=1, description="Travel destination")
    travel_date: str = Field(min_length=1, description="Departure date YYYY-MM-DD")
    return_date: str = Field(min_length=1, description="Return date YYYY-MM-DD")
    travellers: int = Field(ge=1, description="Number of travellers")
    package_price: float = Field(ge=0, description="Agreed total package price")
    advance_paid: float = Field(default=0, ge=0)
    special_requests: str = ""


def read_package_prices() -> Dict[str, float]:
    rows = worksheets["package_prices"].get_all_records()
    prices: Dict[str, float] = {}
    for row in rows:
        destination = str(row.get("destination", "")).strip().lower()
        try:
            prices[destination] = float(row.get("price_per_person") or 0)
        except (TypeError, ValueError):
            continue
    return prices


@tool
def get_package_price(destination: str, travellers: int = 1) -> str:
    """Get the configured base package price for a destination.

    Args:
        destination: Destination name, such as Goa, Ooty, Jaipur or Kerala.
        travellers: Number of travellers.
    """
    if travellers < 1:
        return "Number of travellers must be at least 1."

    prices = read_package_prices()
    key = destination.strip().lower()
    if key not in prices:
        return (
            "No configured package price was found for that destination. "
            "Please contact TravelMate to confirm the price."
        )

    per_person = prices[key]
    return (
        f"{destination.title()} package: INR {per_person:,.2f} per person. "
        f"For {travellers} traveller(s), the base estimate is "
        f"INR {per_person * travellers:,.2f}. This is a configured practice price."
    )


@tool
def find_customer(search_text: str) -> str:
    """Find a TravelMate customer using their name, phone number or customer ID.

    Args:
        search_text: Customer name, phone number or customer ID.
    """
    query = search_text.strip().lower()
    if not query:
        return "Please provide a customer name, phone number or customer ID."

    rows = worksheets["customers"].get_all_records()
    matches = [
        row for row in rows
        if query in str(row.get("customer_id", "")).lower()
        or query in str(row.get("name", "")).lower()
        or query in str(row.get("phone", "")).lower()
        or query in str(row.get("email", "")).lower()
    ]
    return str(matches[:10]) if matches else "No matching customer found."


@tool
def log_booking(
    booking_id: str,
    customer_id: str,
    destination: str,
    travel_date: str,
    return_date: str,
    travellers: int,
    package_price: float,
    advance_paid: float = 0,
    special_requests: str = "",
) -> str:
    """Save a booking after the customer and all booking details are confirmed.

    Args:
        booking_id: Unique booking ID.
        customer_id: Existing TravelMate customer ID.
        destination: Confirmed destination.
        travel_date: Departure date in YYYY-MM-DD format.
        return_date: Return date in YYYY-MM-DD format.
        travellers: Number of travellers.
        package_price: Agreed total package price in INR.
        advance_paid: Advance amount received, if any.
        special_requests: Additional customer requests.
    """
    try:
        booking = TravelBooking(
            booking_id=booking_id,
            customer_id=customer_id,
            destination=destination,
            travel_date=travel_date,
            return_date=return_date,
            travellers=travellers,
            package_price=package_price,
            advance_paid=advance_paid,
            special_requests=special_requests,
        )

        departure = datetime.strptime(booking.travel_date, "%Y-%m-%d").date()
        returning = datetime.strptime(booking.return_date, "%Y-%m-%d").date()
        if returning < departure:
            return "Booking was not saved: return date cannot be before travel date."
        if booking.advance_paid > booking.package_price:
            return "Booking was not saved: advance cannot exceed the package price."

        existing_ids = {
            str(row.get("booking_id", "")).strip()
            for row in worksheets["bookings"].get_all_records()
        }
        if booking.booking_id in existing_ids:
            return f"Booking was not saved: ID {booking.booking_id} already exists."

        customer_ids = {
            str(row.get("customer_id", "")).strip()
            for row in worksheets["customers"].get_all_records()
        }
        if booking.customer_id not in customer_ids:
            return (
                f"Booking was not saved: customer ID {booking.customer_id} "
                "does not exist. Find or register the customer first."
            )

        worksheets["bookings"].append_row([
            booking.booking_id,
            booking.customer_id,
            booking.destination,
            booking.travel_date,
            booking.return_date,
            booking.travellers,
            booking.package_price,
            booking.advance_paid,
            "Pending",
            booking.special_requests,
            datetime.now().isoformat(timespec="seconds"),
        ])
        return (
            f"Booking {booking.booking_id} saved for customer "
            f"{booking.customer_id}. Status: Pending."
        )
    except Exception as exc:
        return f"Booking was not saved: {exc}"


# ---------------------------------------------------------------------------
# 4. TravelMate knowledge base: RAG documents and Chroma embeddings
# ---------------------------------------------------------------------------
travel_facts = [
    "TravelMate helps customers explore and plan travel packages.",
    "Practice destinations currently listed are Goa, Ooty, Jaipur and Kerala.",
    "Customers should share their preferred destination and travel dates.",
    "Customers should provide the number of travellers when requesting a package estimate.",
    "Package prices in the practice sheet are base estimates and should be reconfirmed before payment.",
    "Customers can ask for destination information and general trip-planning guidance.",
    "Customers should share any special requirements before a booking is finalized.",
    "A booking requires a valid customer ID, destination, departure date, return date, traveller count and agreed package price.",
    "A booking is saved with Pending status; saving a practice booking does not mean travel tickets or hotel rooms are confirmed.",
    "Customers can contact TravelMate to confirm availability, inclusions, cancellation terms and final package details.",
    "The knowledge base does not contain live flight availability, hotel inventory, visa rules or real-time weather.",
    "Do not promise specific transport, hotel, meal or sightseeing inclusions unless they are explicitly confirmed.",
]

documents = [
    Document(
        page_content=fact,
        metadata={"fact_number": index + 1, "business": "TravelMate"},
    )
    for index, fact in enumerate(travel_facts)
]

vector_store = None
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_chroma import Chroma

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    chroma_dir = os.path.join(os.path.expanduser("~"), ".chroma_travelmate_day5")
    # Use a dedicated collection and do not delete existing user collections.
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        collection_name="travelmate_day5_knowledge",
        persist_directory=chroma_dir,
    )
    print("ChromaDB vector store initialized.")
except Exception as exc:
    print(f"Chroma/embedding notice: {exc}. Using keyword retrieval fallback.")


def retrieve_context(question: str, top_k: int = 4) -> str:
    """Retrieve relevant TravelMate facts using Chroma or keyword fallback."""
    if vector_store is not None:
        try:
            results = vector_store.similarity_search(question, k=top_k)
            if results:
                return "\n".join(f"- {doc.page_content}" for doc in results)
        except Exception as exc:
            print(f"Vector retrieval fallback: {exc}")

    question_words = {
        word.strip(".,?!:;").lower()
        for word in question.split()
        if len(word.strip(".,?!:;")) > 3
    }
    matches = [
        fact for fact in travel_facts
        if any(word in fact.lower() for word in question_words)
    ]
    if matches:
        return "\n".join(f"- {fact}" for fact in matches[:top_k])
    return "No relevant TravelMate information was found."


@tool
def search_travel_knowledge(question: str) -> str:
    """Search TravelMate's knowledge base for destinations, booking steps,
    package estimates, required details and practice booking policies.

    Args:
        question: The customer's travel-related question.
    """
    return retrieve_context(question)


# ---------------------------------------------------------------------------
# 5. LangGraph agent with RAG and thread-specific conversation memory
# ---------------------------------------------------------------------------
SYSTEM = """You are TravelMate, a helpful travel booking assistant.

TOOLS:
- Use get_package_price for configured package prices.
- Use find_customer to look up an existing customer.
- Use log_booking only after all booking details have been explicitly confirmed.
- Use search_travel_knowledge for general travel and booking-policy questions.

RAG RULES:
- Use retrieved TravelMate facts as evidence for business-specific answers.
- If retrieved facts do not answer a business-specific question, say:
  "I don't have that information. Please confirm with TravelMate."
- Never invent package prices, live availability, hotel or flight details,
  visa rules, cancellation policies, or guaranteed travel arrangements.
- Use get_package_price for configured practice prices.
- Clearly describe prices as practice/base estimates that must be reconfirmed.

BOOKING RULES:
- Never invent customer IDs, travel dates, traveller counts or agreed prices.
- Ask follow-up questions when required booking details are missing.
- Look up the customer before saving a booking.
- Use log_booking only after customer ID, destination, travel dates, traveller
  count, agreed total price and any advance payment have been confirmed.
- A saved booking has Pending status. Do not claim that tickets, hotels or
  travel arrangements are confirmed.
- This is a learning project using Google Sheets or local in-memory storage,
  not a live travel reservation platform.

Be clear, concise and friendly.
"""

checkpointer = InMemorySaver()
agent = create_agent(
    model=llm,
    tools=[
        get_package_price,
        find_customer,
        log_booking,
        search_travel_knowledge,
    ],
    system_prompt=SYSTEM,
    checkpointer=checkpointer,
)


def chat_with_thread(message: str, thread_id: str = "customer_1") -> str:
    """Chat with the agent while keeping each thread's memory separate."""
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": message}]},
            config={"configurable": {"thread_id": thread_id}},
        )
        last_message = result["messages"][-1]
        content = getattr(last_message, "content", "")
        return content if isinstance(content, str) else str(content)
    except Exception as exc:
        return f"Error: {exc}"


# ---------------------------------------------------------------------------
# 6. Execution and test suite
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 65)
    print("DAY 5: TravelMate RAG Knowledge Retrieval & Agent Guardrails")
    print("=" * 65)

    test_questions = [
        "Which destinations are listed in the TravelMate practice packages?",
        "What details are required to create a booking?",
        "What is the package estimate for two people travelling to Goa?",
        "Can you guarantee that my hotel is available tomorrow?",
        "Does saving a booking mean my tickets are confirmed?",
    ]

    for question in test_questions:
        print("\nQUESTION:", question)
        print("ANSWER:", chat_with_thread(question, "travelmate_test_customer"))

    print("\n" + "=" * 65)
    print("DAY 5: Thread Separation & Memory Isolation Test")
    print("=" * 65)
    print(
        "Customer A (introducing):",
        chat_with_thread("My name is Test Traveller A.", "traveller_A"),
    )
    print(
        "Customer B (asking for unshared name):",
        chat_with_thread("What name did I tell you?", "traveller_B"),
    )
    print(
        "Customer A (asking own name):",
        chat_with_thread("What name did I tell you?", "traveller_A"),
    )

    print("\n" + "=" * 65)
    print("Day 5 tests completed.")
    print("Review the Google Sheets bookings tab if running in Colab.")
    print("In local mode, the sample data remains in memory for this run.")
