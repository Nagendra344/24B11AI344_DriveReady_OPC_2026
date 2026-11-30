# Day 4 - Travel Booking Assistant

## Task Description
This is the TravelMate adaptation of the supplied Day-4 Balu Tailors practice task. It preserves the original learning objectives while changing the business domain to travel bookings.

## Concepts Covered
- Groq LLM integration using `ChatGroq`
- Google Colab authentication and Google Sheets using `gspread`
- Worksheet creation for customers, bookings, and package prices
- Pydantic `TravelBooking` model for structured validation
- LangChain tools: `get_package_price`, `find_customer`, and `log_booking`
- Structured extraction of booking details from unstructured messages
- Comparing a poorly described tool (`tool1`) with a clearly named tool
- LangChain agent execution trace and model/tool call counts

## Sample Packages
| Package | Sample price per traveller |
|---|---:|
| Goa | ₹8,500 |
| Ooty | ₹7,200 |
| Jaipur | ₹11,500 |
| Kerala | ₹14,500 |

These are illustrative practice prices, not live travel quotes.

## Requirements
Run in Google Colab. Install:

```python
!pip install -q langchain langchain-groq gspread pydantic google-auth
```

Add `GROQ_API_KEY` to Google Colab Secrets. Do not hardcode or upload API keys.

## How to Run
1. Open Google Colab.
2. Upload `AgenticAI_Day4.py` or paste it into notebook cells.
3. Add `GROQ_API_KEY` to Colab Secrets.
4. Run the cells in order and complete Google account authentication.
5. Open the printed Google Sheets URL to inspect the practice worksheets.

## Google Sheets Tabs
- `customers`: customer details used for lookup.
- `bookings`: travel booking records.
- `price_settings`: sample package prices.

The script creates the `TravelMate Day4 Practice` spreadsheet if it does not exist.

## Important Notes
- This is a training demo, not a live booking service.
- `log_booking` writes a row only when explicitly called.
- The optional sample booking write is commented out by default.
- A saved booking is assigned `Pending`; it is not a confirmed reservation.
- Do not place real customer personal information or secrets in a public GitHub repository.

## Learning Outcome
Learned to connect an LLM to business tools, use Google Sheets as a practice data store, validate structured records with Pydantic, extract booking details from natural language, improve tool descriptions, and inspect agent execution traces.
