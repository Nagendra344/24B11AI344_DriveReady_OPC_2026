"""Day 4 - Travel Booking Assistant (TravelMate).

Adapted from the supplied Balu Tailors Day-4 task.
Concepts: Groq, Google Sheets, Pydantic, LangChain tools, structured output,
tool-description experiment, and agent trace counting.

Run in Google Colab. Add GROQ_API_KEY to Colab Secrets first.
This is a training demo, not a live booking system.
"""
import os
from typing import Optional, Literal

from google.colab import userdata, auth
from langchain_groq import ChatGroq
import gspread
from google.auth import default
from pydantic import BaseModel, Field
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage

# 1. Groq setup
try:
    if not os.environ.get("GROQ_API_KEY"):
        os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
except Exception:
    pass
if not os.environ.get("GROQ_API_KEY"):
    raise EnvironmentError("Add GROQ_API_KEY to Colab Secrets.")

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"),
    temperature=0.2,
    max_retries=3,
)

# 2. Google Sheets setup
auth.authenticate_user()
creds, _ = default()
gc = gspread.authorize(creds)
SHEET_NAME = "TravelMate Day4 Practice"

try:
    sh = gc.open(SHEET_NAME)
except gspread.SpreadsheetNotFound:
    sh = gc.create(SHEET_NAME)

HEADERS = {
    "customers": ["id", "customer_code", "name", "phone", "notes"],
    "bookings": [
        "id", "booking_number", "customer_id", "destination", "package_name",
        "travel_date", "return_date", "travellers", "status", "price",
        "advance", "notes", "hotel_preference", "transport_preference",
        "created_at", "updated_at"
    ],
    "price_settings": [
        "id", "goa_price", "ooty_price", "jaipur_price", "kerala_price",
        "updated_at"
    ],
}
worksheets = {}
existing = [w.title for w in sh.worksheets()]
for title, headers in HEADERS.items():
    if title in existing:
        ws = sh.worksheet(title)
    else:
        ws = sh.add_worksheet(title=title, rows=1000, cols=len(headers))
        ws.append_row(headers)
    worksheets[title] = ws

if len(worksheets["price_settings"].get_all_values()) < 2:
    worksheets["price_settings"].append_row(
        ["default", 8500, 7200, 11500, 14500, ""]
    )
print("Practice spreadsheet:", sh.url)

# 3. Pydantic structured booking record
class TravelBooking(BaseModel):
    id: Optional[str] = Field(default=None, description="Unique booking ID")
    booking_number: Optional[str] = None
    customer_id: Optional[str] = Field(default=None, description="Existing customer ID")
    destination: Optional[str] = None
    package_name: Optional[str] = None
    travel_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    return_date: Optional[str] = Field(default=None, description="YYYY-MM-DD")
    travellers: Optional[int] = Field(default=None, ge=1)
    status: Literal["Pending", "Confirmed", "Completed", "Cancelled"] = "Pending"
    price: Optional[float] = Field(default=None, ge=0)
    advance: Optional[float] = Field(default=0, ge=0)
    notes: Optional[str] = ""
    hotel_preference: Optional[str] = ""
    transport_preference: Optional[str] = ""

# 4. Google Sheets price lookup
def read_prices():
    rows = worksheets["price_settings"].get_all_records()
    if not rows:
        return {}
    row = rows[-1]
    return {
        "goa": float(row.get("goa_price") or 0),
        "ooty": float(row.get("ooty_price") or 0),
        "jaipur": float(row.get("jaipur_price") or 0),
        "kerala": float(row.get("kerala_price") or 0),
    }

@tool
def get_package_price(package_name: str, travellers: int = 1) -> str:
    """Get the sample base price for Goa, Ooty, Jaipur, or Kerala package.

    Args:
        package_name: Package or destination name.
        travellers: Number of travellers.
    """
    if travellers < 1:
        return "Number of travellers must be at least 1."
    prices = read_prices()
    key = package_name.lower().strip()
    match = next((k for k in prices if k in key or key in k), None)
    if not match:
        return "Price not found. Available packages: " + ", ".join(prices)
    return f"{travellers} {match.title()} traveller(s): Rs {prices[match] * travellers:.2f} total (sample price)"

@tool
def find_customer(search_text: str) -> str:
    """Find a customer by name, phone number, customer code, or ID.

    Args:
        search_text: Customer name, phone, customer code, or ID.
    """
    rows = worksheets["customers"].get_all_records()
    q = search_text.lower().strip()
    matches = [
        r for r in rows
        if q in str(r.get("id", "")).lower()
        or q in str(r.get("customer_code", "")).lower()
        or q in str(r.get("name", "")).lower()
        or q in str(r.get("phone", ""))
    ]
    return str(matches[:10]) if matches else "No matching customer found."

# 5. Structured extraction from messy customer messages
booking_extractor = llm.with_structured_output(TravelBooking)
messy_messages = [
    "Ravi C001 wants Goa for 2 people, travel 2026-12-05, return 2026-12-08. Total 17000, paid 5000 advance. Sea-view hotel.",
    "C002 wants Ooty for 3 travellers from 2026-12-15. Return date and price are not decided.",
    "C003 wants Jaipur for 2 people, travel 2027-01-10, return 2027-01-14. Budget Rs 23000.",
    "C004 wants Kerala for 4 travellers, travel 2026-12-20, return 2026-12-25. Prefers a private cab.",
    "C005 asks about Goa for two people. Dates and price are not confirmed."
]
for i, message in enumerate(messy_messages, start=1):
    print(f"\\n--- Booking message {i} ---")
    print(message)
    print(booking_extractor.invoke(message).model_dump())

# 6. Google Sheets booking logging tool
@tool
def log_booking(
    id: str, customer_id: str, destination: str, package_name: str,
    travel_date: str, return_date: str, travellers: int, price: float,
    advance: float = 0, notes: str = "", hotel_preference: str = "",
    transport_preference: str = ""
) -> str:
    """Validate and save a confirmed-details booking as Pending in Google Sheets.

    Use only after customer ID, destination, dates, traveller count, and
    agreed price are confirmed. This tool writes to the practice spreadsheet.

    Args:
        id: Unique booking ID.
        customer_id: Existing customer ID.
        destination: Travel destination.
        package_name: Selected travel package.
        travel_date: Start date in YYYY-MM-DD format.
        return_date: Return date in YYYY-MM-DD format.
        travellers: Number of travellers.
        price: Agreed total price.
        advance: Advance amount received.
        notes: Additional booking notes.
        hotel_preference: Hotel preference.
        transport_preference: Transport preference.
    """
    try:
        record = TravelBooking(
            id=id, customer_id=customer_id, destination=destination,
            package_name=package_name, travel_date=travel_date,
            return_date=return_date, travellers=travellers, price=price,
            advance=advance, notes=notes, hotel_preference=hotel_preference,
            transport_preference=transport_preference, status="Pending"
        )
        worksheets["bookings"].append_row([
            record.id, record.booking_number or "", record.customer_id,
            record.destination, record.package_name, record.travel_date,
            record.return_date, record.travellers, record.status, record.price,
            record.advance, record.notes, record.hotel_preference,
            record.transport_preference, "", ""
        ])
        return f"Booking {record.id} saved as Pending for {record.customer_id}."
    except Exception as e:
        return f"Booking was not saved: {e}"

# 7. Agent instructions and poor-vs-clear tool description experiment
SYSTEM = """You are the TravelMate booking assistant.
Use get_package_price for sample package prices and find_customer to search customers.
Use log_booking only when all required details are confirmed.
Never invent customer IDs, dates, traveller counts, or prices.
Ask follow-up questions when details are missing.
A logged booking remains Pending; do not claim it is confirmed.
This is a Google Sheets training exercise, not a live booking service."""

@tool
def tool1(package_name: str, travellers: int = 1) -> str:
    """does stuff"""
    return get_package_price.invoke({
        "package_name": package_name, "travellers": travellers
    })

bad_agent = create_agent(
    model=llm, tools=[tool1, find_customer, log_booking], system_prompt=SYSTEM
)
bad_result = bad_agent.invoke({"messages": [{
    "role": "user",
    "content": "Use tool1 to find the total price for 2 Goa travellers."
}]})
print("\\nPoorly described tool test:")
for message in bad_result["messages"]:
    message.pretty_print()

# Restore clear tool name and description.
agent = create_agent(
    model=llm,
    tools=[get_package_price, find_customer, log_booking],
    system_prompt=SYSTEM
)
print("\\nTool restored: get_package_price")

# 8. Inspect agent trace and count model/tool calls.
question = "What is the sample base price for 2 Goa travellers?"
trace_result = agent.invoke({"messages": [{"role": "user", "content": question}]})
print("\\nQUESTION:", question)
print("--- FULL TRACE ---")
for message in trace_result["messages"]:
    message.pretty_print()

model_calls = sum(isinstance(m, AIMessage) for m in trace_result["messages"])
tool_calls = sum(len(getattr(m, "tool_calls", []) or []) for m in trace_result["messages"])
tool_results = sum(isinstance(m, ToolMessage) for m in trace_result["messages"])
print("\\n--- TRACE COUNTS ---")
print("Model calls (AI messages):", model_calls)
print("Tool calls requested:", tool_calls)
print("Tool results returned:", tool_results)

# Optional practice write is intentionally disabled by default.
# Uncomment only after verifying the customer ID and reviewing the sheet:
#
# print(log_booking.invoke({
#     "id": "DEMO001", "customer_id": "C001", "destination": "Goa",
#     "package_name": "Goa Weekend", "travel_date": "2026-12-05",
#     "return_date": "2026-12-08", "travellers": 2, "price": 17000,
#     "advance": 5000, "notes": "Practice booking only",
#     "hotel_preference": "Sea-view hotel"
# }))
