# Sports Deep Research Agentic System

A Python-based agentic system for conducting comprehensive sports research. The system uses multiple AI agents for requirement gathering, planning, online search, synthesis, citation formatting, and quality review, with guardrails to ensure only sports-related queries are processed.

---

## Features

- **Multi-Agent Workflow**: The system consists of Requirement Gathering, Planning, Search, Lead Research, Citations, Reflection, and Admin Manager agents.
- **Sports Guardrail**: Prevents non-sports queries from being processed.
- **Online Search Integration**: Uses TavilyClient to gather the latest sports statistics, news, and information.
- **JSON-Based Data Handling**: Stores user research sessions in a structured JSON file (`sports_history.json`).
- **Modular and Extensible**: Easily add new agents, tools, or guardrails.
- **Async & Nested Event Loops**: Compatible with Jupyter and async Python environments.

---

## Requirements

- Python 3.10+
- Dependencies in `requirements.txt`:
  ```text
  openai
  nest_asyncio
  python-dotenv
  pydantic
  tavily
