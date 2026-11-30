# Day 5 - TravelMate Booking Assistant

This is the Day-5 adaptation of the original workshop assistant task. It keeps the same core learning concepts but changes the business example to a **Travel Booking Assistant**.

## Concepts covered

1. **RAG (Retrieval-Augmented Generation):** TravelMate retrieves relevant facts from its travel knowledge base before answering business-specific questions.
2. **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` converts knowledge-base text into vector embeddings.
3. **ChromaDB:** Stores and searches the embedded TravelMate knowledge.
4. **LangChain tools:** The agent can retrieve package estimates, find customers, save bookings, and search travel knowledge.
5. **Pydantic validation:** `TravelBooking` validates required booking information and numeric values.
6. **LangGraph checkpointing:** `InMemorySaver` keeps conversation state by `thread_id`.
7. **Thread isolation:** Separate thread IDs keep Customer A's conversation separate from Customer B's conversation.
8. **Storage:** Google Sheets is used in Google Colab. A local in-memory fallback is included for practice.

## Files

- `AgenticAI_Day5.py` - complete Day-5 Python task
- `README.md` - setup and explanation
- `requirements.txt` - required packages

## Run in Google Colab

1. Upload `AgenticAI_Day5.py` to Google Colab or open it in a notebook.
2. Install dependencies:

   ```python
   !pip install -r requirements.txt
   ```

   If the requirements file is not uploaded to Colab, run:

   ```python
   !pip install langchain langchain-groq langgraph langchain-chroma langchain-huggingface sentence-transformers chromadb gspread google-auth python-dotenv pydantic
   ```

3. In Colab, open **Secrets** (key icon) and add `GROQ_API_KEY`. Enable notebook access to the secret.
4. Run the script.
5. Authenticate your Google account when prompted.
6. The script creates or opens a Google spreadsheet named **TravelMate Day5 Practice** with `customers`, `bookings`, and `package_prices` tabs.

## Run locally

1. Install Python 3.10 or newer.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the same folder:

   ```env
   GROQ_API_KEY=your_groq_api_key
   GROQ_MODEL=openai/gpt-oss-20b
   ```

4. Run:

   ```bash
   python AgenticAI_Day5.py
   ```

When Google Colab is unavailable, the program uses in-memory sample data. Local in-memory data is not saved after the program exits.

## Practice package prices

The script seeds these illustrative prices in the practice sheet:

| Destination | Base price per person |
|---|---:|
| Goa | INR 8,500 |
| Ooty | INR 7,200 |
| Jaipur | INR 11,500 |
| Kerala | INR 14,500 |

These are sample learning values, not live offers. Confirm actual prices before making a real booking.

## Important notes

- The booking tool saves a booking with **Pending** status only after the required details are confirmed.
- Saving a row does not book real flights, hotels, or tickets.
- The knowledge base does not provide live availability, weather, visa rules, or current travel restrictions.
- Conversation memory uses `InMemorySaver`; it is intended for this practice run and is not permanent storage.
- ChromaDB uses a dedicated TravelMate collection and does not intentionally delete other collections.
