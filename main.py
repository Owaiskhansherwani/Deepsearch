import os
import json
import nest_asyncio
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import OpenAIChatCompletionsModel, Agent, Runner, function_tool, ModelSettings,GuardrailFunctionOutput,TResponseInputItem, input_guardrail,RunContextWrapper
from pydantic import BaseModel
from tavily import TavilyClient

# Enable nested event loops (for Jupyter/async environments)
nest_asyncio.apply()

# ====== CONFIG ======cd
load_dotenv(override=True)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_BASE_URL = os.getenv("GEMINI_BASE_URL")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
PROFILE_FILE = os.getenv("PROFILE_FILE", "sports_history.json")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ====== CLIENTS ======
external_client = AsyncOpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL)
model = OpenAIChatCompletionsModel(model="gemini-2.5-flash", openai_client=external_client)
tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


# ====== JSON HELPERS ======
def load_research_history():
    """Load all research history from file."""
    if os.path.exists(PROFILE_FILE):
        with open(PROFILE_FILE, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return {"research_sessions": []}
    return {"research_sessions": []}


def save_research_history(data):
    """Save all research history to file."""
    with open(PROFILE_FILE, "w") as f:
        json.dump(data, f, indent=2)


def save_research_record(user_profile, research_result):
    """
    Save a user profile and their research session.
    """
    if "email" not in user_profile:
        raise ValueError("Profile must contain an 'email' field.")

    data = load_research_history()
    sessions = data["research_sessions"]

    for session in sessions:
        if session["user_profile"]["email"].lower() == user_profile["email"].lower():
            session["research_history"].append(research_result)
            save_research_history(data)
            return session

    new_session = {
        "user_profile": user_profile,
        "research_history": [research_result]
    }
    sessions.append(new_session)
    save_research_history(data)
    return new_session


@function_tool
def tavily_search(query: str) -> str:
    """Search online for sports information, statistics, and research."""
    if not query:
        return json.dumps({"error": "Query is empty."})

    response = tavily_client.search(query=query)
    if "results" in response and response["results"]:
        top_results = response["results"][:5]
        search_results = [{
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "snippet": r.get("snippet", ""),
            "score": r.get("score", 0)
        } for r in top_results]
        return json.dumps({
            "query": query,
            "results": search_results,
            "total_results": len(top_results)
        })
    return json.dumps({"message": "No results found.", "results": []})

# ====== GUARDRAILS ======

class SportsGuardrailOutput(BaseModel):
    is_sports_question: bool
    reasoning: str

sports_guardrail_agent = Agent(
    name="Sports Guardrail Check",
    instructions=(
        "Check if the user input is strictly related to sports research. "
        "Output JSON matching the Pydantic model: { 'is_sports_question': true/false, 'reasoning': 'explain if not sports' }"
    ),
    output_type=SportsGuardrailOutput,
)
@input_guardrail
async def sports_guardrail(
    ctx: RunContextWrapper[None],
    agent: Agent,
    input: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    result = await Runner.run(sports_guardrail_agent, input, context=ctx.context)

    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_sports_question,  # tripwire triggers if NOT sports
    )


# ====== AGENTS WITH HANDOFFS ======
requirement_gathering_agent = Agent(
    name="Requirement Gathering Agent",
    model=model,
    instructions=(
        "Collect user details and clarify their sports research question. "
        "Extract: name, email, research_topic, specific_interests, research_depth. "
        "Output strictly JSON with keys: 'user_profile' and 'research_question'."
        "delegate to the planning_agent"
    ),
    model_settings=ModelSettings(temperature=0.3),
    input_guardrails=[sports_guardrail],
)

planning_agent = Agent(
    name="Planning Agent",
    model=model,
    instructions=(
        "Input: JSON from Requirement Gathering Agent. "
        "Break down the research question into 3-5 specific searchable tasks. "
        "Output JSON with keys: 'original_question', 'research_tasks' (array), 'priority_order'."
        "Mandatory delegate to the search_agent"
    ),
    model_settings=ModelSettings(temperature=0.3)
)

search_agent = Agent(
    name="Search Agent",
    model=model,
    instructions=(
        "Input: JSON with research tasks from Planning Agent. "
        "Use tavily_search tool to research each task thoroughly."
        "Output JSON with keys: 'task_results' (array with task, findings, sources with url), 'search_summary'."
        "delegate to the lead_research_agent"
    ),
    tools=[tavily_search],
    model_settings=ModelSettings(temperature=0.5, tool_choice="required")
)

lead_research_agent = Agent(
    name="Lead Research Agent (Orchestrator)",
    model=model,
    instructions=(
        "Input: JSON with search results from Search Agent. "
        "Synthesize all findings, identify patterns, conflicts, and insights. "
        "Use tavily_search if additional clarification is needed. "
        "Output JSON with keys: 'synthesis', 'key_findings', 'conflicts', 'recommendations'."
        "Mandatory delegate to the search_agent"
    ),
    tools=[tavily_search],
    model_settings=ModelSettings(temperature=0.4, tool_choice="required")
)

citations_agent = Agent(
    name="Citations Agent",
    model=model,
    instructions=(
        "Input: JSON with synthesized research from Lead Research Agent. "
        "Format proper citations and references for all sources. "
        "Output JSON with keys: 'cited_content', 'references' (numbered), 'source_quality_ratings'."
    ),
    model_settings=ModelSettings(temperature=0.2)
)

reflection_agent = Agent(
    name="Reflection Agent",
    model=model,
    instructions=(
        "Input: JSON with cited research from Citations Agent. "
        "Review for completeness, bias, accuracy, and suggest improvements. "
        "Output JSON with keys: 'quality_assessment', 'bias_check', 'completeness_score', 'improvement_suggestions'."
    ),
    model_settings=ModelSettings(temperature=0.3)
)

admin_manager_agent = Agent(
    name="Admin Manager Agent",
    model=model,
    instructions=(
        "Combine all outputs into a comprehensive final research report. "
        "Create JSON with: 'user_profile', 'research_question', 'research_tasks', "
        "'findings', 'synthesis', 'citations', 'quality_review', 'final_report'. "
        "No extra text, just clean JSON."
    ),
    model_settings=ModelSettings(temperature=0.3)
)

# ====== SET UP HANDOFFS AFTER ALL AGENTS ARE DEFINED ======
requirement_gathering_agent.handoffs = [planning_agent]
planning_agent.handoffs = [search_agent]
search_agent.handoffs = [lead_research_agent]

# ====== MAIN RUNNER ======
async def main():
    runner = Runner()

    # Step 1: Requirement Gathering
    user_input = (
        "Name: Owais Khan, Email: owaiskhansherwani@hotmail.com, "
        "Research Topic: Cristiano Ronaldo vs Lionel Messi, "
        "Specific Interests: playing style comparison, career achievements, "
        "training routines, physical fitness, injury history, mental toughness, off-field impact, "
        "Research Depth: comprehensive sports analysis report"
    )      

    try:
        print("Step 1: Requirement Gathering...")
        requirement_result = runner.run_sync(requirement_gathering_agent, user_input, max_turns=2)
        print("=== Requirement Gathering Output ===\n", requirement_result.final_output)
    except Exception as e:
        print("Error in Requirement Gathering:", str(e))
        return

    requirement_result = runner.run_sync(requirement_gathering_agent, user_input, max_turns=2)
    print("=== Requirement Gathering Output ===\n", requirement_result.final_output)

    # Step 2: Planning (receives handoff from requirement gathering)
    print("\n Step 2: Planning Research Tasks...")
    planning_result = runner.run_sync(planning_agent, requirement_result.final_output, max_turns=2)
    print("=== Planning Agent Output ===\n", planning_result.final_output)

    # Step 3: Search Agent (receives handoff from planning)
    print("\n Step 3: Conducting Research Searches...")
    search_result = runner.run_sync(search_agent, planning_result.final_output, max_turns=2)
    print("=== Search Agent Output ===\n", search_result.final_output)

    # Step 4: Lead Research Agent - Orchestrator (receives handoff from search)
    print("\n Step 4: Lead Research & Synthesis...")
    lead_research_result = runner.run_sync(lead_research_agent, search_result.final_output, max_turns=2)
    print("=== Lead Research Agent Output ===\n", lead_research_result.final_output)

    # Step 5: Citations Agent (receives handoff from lead research)
    print("\n Step 5: Formatting Citations...")
    citations_result = runner.run_sync(citations_agent, lead_research_result.final_output, max_turns=2)
    print("=== Citations Agent Output ===\n", citations_result.final_output)

    # Step 6: Reflection Agent (receives handoff from citations)
    print("\n Step 6: Quality Review & Reflection...")
    reflection_result = runner.run_sync(reflection_agent, citations_result.final_output, max_turns=2)
    print("=== Reflection Agent Output ===\n", reflection_result.final_output)

    # Step 7: Admin Manager - Final Consolidation (receives handoff from reflection)
    print("\n Step 7: Final Report Generation...")
    consolidation_input = (
            requirement_result.final_output + " " +
            planning_result.final_output + " " +
            search_result.final_output + " " +
            lead_research_result.final_output + " " +
            citations_result.final_output + " " +
            reflection_result.final_output
    )

    admin_manager_result = runner.run_sync(admin_manager_agent, consolidation_input, max_turns=2)
    print("=== FINAL COMPREHENSIVE REPORT ===\n", admin_manager_result.final_output)


# ====== RUN ======
if __name__ == "__main__":
    print("=" * 60)
    print("SPORTS DEEP RESEARCH AGENTIC SYSTEM")
    print("=" * 60)
    asyncio.run(main())
