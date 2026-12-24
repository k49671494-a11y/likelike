"""The AI part of the app: one search tool, one agent, one task."""
import os
from datetime import date

# Turn off CrewAI's usage tracking (must be set before importing crewai)
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Task
from crewai.tools import tool
from ddgs import DDGS

MODEL = "groq/openai/gpt-oss-120b"  # "groq/" tells CrewAI to use Groq


def run_research(topic: str, api_key: str):
    """Research a topic. Returns (report_text, list_of_sources)."""
    sources = {}  # url -> title, filled in by the search tool

    @tool("web_search")
    def web_search(query: str) -> str:
        """Search the web with DuckDuckGo. Input is a short search query."""
        try:
            results = DDGS().text(query, max_results=4)
        except Exception as error:
            return f"Search failed: {error}. Try a different query."

        lines = []
        for r in results:
            sources[r["href"]] = r["title"]
            # Keep text short to stay inside Groq's free token limit
            lines.append(f"{r['title']}\n{r['href']}\n{r['body'][:300]}")
        return "\n\n".join(lines) or "No results found."

    llm = LLM(
        model=MODEL,
        api_key=api_key,
        temperature=0.3,
        max_tokens=2500,
        reasoning_effort="low",
        num_retries=3,  # retry if Groq says "slow down"
    )

    researcher = Agent(
        role="Research Analyst",
        goal="Write accurate, clear research reports based on web search results",
        backstory="You are a careful researcher who never invents facts or links.",
        tools=[web_search],
        llm=llm,
        max_iter=5,  # stops the agent from looping forever
        allow_delegation=False,
        verbose=True,  # shows the agent's steps in the Streamlit logs
    )

    task = Task(
        description=(
            f"Today is {date.today():%d %B %Y}. Research this topic: {topic}\n"
            "Use the web_search tool 2 times with different queries, then write "
            "the report using only what you found."
        ),
        expected_output=(
            "A Markdown report of 500 to 700 words with these headings: Title, "
            "Summary, Key Findings, Analysis, Conclusion. Do not add a sources list."
        ),
        agent=researcher,
    )

    result = Crew(agents=[researcher], tasks=[task]).kickoff()
    return result.raw, list(sources.items())
