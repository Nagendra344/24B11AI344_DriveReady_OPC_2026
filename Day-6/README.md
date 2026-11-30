# Agentic AI - Day 6: Travel Booking Assistant

## Project Overview

This project adapts the Day 6 **Multi-Agent Orchestration & Intent Routing with LangGraph** task into a Travel Booking Assistant.

The workflow uses LangGraph's `StateGraph` to classify a traveller's message and route it to a specialized agent.

## Day 6 Concepts Covered

1. **StateGraph Architecture** - Defines the workflow and its nodes, edges, start and end points.
2. **Intent-Based Routing** - Classifies messages into `booking`, `faq` or `other`.
3. **Specialized FAQ Agent** - Handles destination questions, sample package prices and booking-request lookups.
4. **Specialized Booking Agent** - Collects trip details and prepares a booking request.
5. **Business Tools** - Destination search, sample price calculation, request lookup and request saving.
6. **State Streaming** - Uses `graph.stream(..., stream_mode="updates")` to display node execution updates.

## Architecture

```text
                  START
                    |
                classify
                    |
          Intent-based routing
             /      |      \
           FAQ    Booking   Other
            |        |        |
         FAQ Agent Booking   Greeting
            |      Agent    Response
            \        |        /
                    END
```

## Technologies

- Python
- LangChain
- LangGraph
- Groq API
- Pydantic
- python-dotenv

## Project Files

```text
Day-6-Travel-Booking-Assistant/
├── AgenticAI_Day6.py
├── README.md
├── requirements.txt
├── .env
└── booking_requests.json   # Created when a request is saved
```

## Setup Instructions

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure the Groq API key

Create a `.env` file in the project folder:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

Get an API key from [Groq Console](https://console.groq.com/keys).

Do not upload `.env` or expose your API key on GitHub. Add `.env` to `.gitignore`.

### 4. Run the program

```powershell
python AgenticAI_Day6.py
```

## Sample Test Messages

- `What are the highlights of Goa?`
- `What is the sample package price for Manali for 3 travellers?`
- `I want to plan a trip to Kerala for two travellers.`
- `Hello, good morning!`

The program displays streamed LangGraph node updates and the final intent and response.

## Booking Request Storage

Confirmed practice booking requests are stored in `booking_requests.json`.

**Important:** This is an educational workflow. The sample destination data and prices are not live travel information. Saving a request does not book or reserve a real flight, hotel or tour.

## GitHub Upload

Upload these files:

- `AgenticAI_Day6.py`
- `README.md`
- `requirements.txt`

Do not upload `.env`, your API key, or your virtual environment folder.
