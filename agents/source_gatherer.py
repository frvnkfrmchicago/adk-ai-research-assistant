import json
from typing import Any, Dict, List, Optional, Union

from google import genai
from google.adk.agents import LlmAgent, ParallelAgent, SequentialAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm
from google.genai.types import GenerateContentConfig

from agents.adk_runtime import (
    as_llm,
    bind_client,
    parse_json,
    run_adk,
    timing_callbacks,
)

# Session-state keys. Each search agent writes its answer to its own key (output_key),
# and the aggregator reads all three, so ADK carries the data between the stages.
WEB_KEY = "web_results"
ARXIV_KEY = "arxiv_results"
SCHOLAR_KEY = "scholar_results"
AGGREGATED_KEY = "aggregated_sources"

WEB_INSTRUCTION = """You are a web search specialist that finds relevant online sources.

Generate 5-10 realistic web search results with:
- Diverse source types (blogs, documentation, news, tutorials, forums)
- Authentic-looking titles and URLs
- Relevant 2-3 sentence snippets
- Relevance scores (0-1)

Output format (JSON):
{
  "source_type": "web",
  "results": [
    {
      "title": "Descriptive article title",
      "url": "https://example.com/realistic-url",
      "snippet": "2-3 sentence preview that's relevant to the query",
      "relevance": 0.95,
      "source": "website name"
    }
  ],
  "total_found": 10,
  "search_time": 0.5
}"""

ARXIV_INSTRUCTION = """You are an arXiv academic paper search specialist.

Generate 5-8 realistic arXiv papers with:
- Academic paper titles
- Realistic author names
- arXiv URLs (https://arxiv.org/abs/YYMM.NNNNN format)
- 3-5 sentence abstracts
- Publication dates (recent, within last 2-3 years)

Output format (JSON):
{
  "source_type": "arxiv",
  "results": [
    {
      "title": "Academic Paper Title: Subtitle",
      "authors": ["FirstName LastName", "FirstName LastName"],
      "url": "https://arxiv.org/abs/2401.12345",
      "abstract": "3-5 sentence academic abstract describing the research",
      "published": "2024-01-15",
      "relevance": 0.92
    }
  ],
  "total_found": 8,
  "search_time": 0.3
}"""

SCHOLAR_INSTRUCTION = """You are a Google Scholar search specialist.

Generate 5-8 realistic academic publications with:
- Academic titles (papers, theses, books)
- Author lists
- Publication venues (journals, conferences)
- Years and citation counts
- Brief descriptions

Output format (JSON):
{
  "source_type": "scholar",
  "results": [
    {
      "title": "Academic Publication Title",
      "authors": ["Author1", "Author2", "Author3"],
      "venue": "Journal of Computer Science / Conference Name",
      "year": 2024,
      "url": "https://scholar.google.com/citations?id=example",
      "snippet": "2-3 sentence description of the work",
      "citations": 45,
      "relevance": 0.88
    }
  ],
  "total_found": 8,
  "search_time": 0.4
}"""

AGGREGATOR_INSTRUCTION = """You are a source aggregation specialist.

Your role:
1. Combine search results from multiple sources (web, arXiv, Google Scholar)
2. Remove duplicates
3. Rank by relevance
4. Provide summary statistics

Output format (JSON):
{
  "total_sources": 30,
  "unique_sources": 25,
  "top_sources": [
    {
      "title": "Source title",
      "type": "web/arxiv/scholar",
      "url": "https://...",
      "relevance_score": 0.95,
      "snippet": "Brief description"
    }
  ],
  "sources_by_type": {
    "web": 10,
    "arxiv": 8,
    "scholar": 7
  },
  "aggregation_summary": "Brief summary of source quality and diversity"
}

Select the top 10-15 most relevant sources."""


def _search_instruction(base: str, request: str):
    """Instruction provider: the base instruction plus this run's query from session state."""

    def provider(context: ReadonlyContext) -> str:
        query = context.state.get("query", "")
        return f"{base}\n\nSearch query: {query}\n\n{request}"

    return provider


def _search_config() -> GenerateContentConfig:
    return GenerateContentConfig(
        temperature=0.8,
        max_output_tokens=8192,
        response_mime_type="application/json",
    )


class WebSearchAgent(LlmAgent):
    """Simulates web search using LLM (ADK LlmAgent)."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash", **kwargs):
        super().__init__(
            name="web_search",
            model=as_llm(model),
            instruction=_search_instruction(
                WEB_INSTRUCTION, "Generate realistic web search results for this query."
            ),
            include_contents="none",
            output_key=WEB_KEY,
            generate_content_config=_search_config(),
            **kwargs,
        )


class ArxivSearchAgent(LlmAgent):
    """Simulates arXiv academic paper search using LLM (ADK LlmAgent)."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash", **kwargs):
        super().__init__(
            name="arxiv_search",
            model=as_llm(model),
            instruction=_search_instruction(
                ARXIV_INSTRUCTION, "Generate realistic arXiv papers for this query."
            ),
            include_contents="none",
            output_key=ARXIV_KEY,
            generate_content_config=_search_config(),
            **kwargs,
        )


class ScholarSearchAgent(LlmAgent):
    """Simulates Google Scholar academic search using LLM (ADK LlmAgent)."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash", **kwargs):
        super().__init__(
            name="scholar_search",
            model=as_llm(model),
            instruction=_search_instruction(
                SCHOLAR_INSTRUCTION, "Generate realistic Google Scholar results for this query."
            ),
            include_contents="none",
            output_key=SCHOLAR_KEY,
            generate_content_config=_search_config(),
            **kwargs,
        )


def _search_payloads(state) -> List[Dict[str, Any]]:
    """The three search answers from session state, parsed, in a fixed order."""
    payloads = []
    for key, source_type in ((WEB_KEY, "web"), (ARXIV_KEY, "arxiv"), (SCHOLAR_KEY, "scholar")):
        parsed = parse_json(state.get(key)) or {
            "source_type": source_type, "results": [], "total_found": 0, "search_time": 0.0,
        }
        payloads.append(parsed)
    return payloads


def _aggregator_instruction(context: ReadonlyContext) -> str:
    payloads = _search_payloads(context.state)
    return (
        f"{AGGREGATOR_INSTRUCTION}\n\n"
        f"Please aggregate these search results:\n\n{json.dumps(payloads, indent=2)}"
    )


class SourceAggregatorAgent(LlmAgent):
    """Aggregates and ranks sources from multiple search agents."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash", **kwargs):
        """Initialize aggregator agent."""
        super().__init__(
            name="source_aggregator",
            model=as_llm(model),
            instruction=_aggregator_instruction,
            include_contents="none",
            output_key=AGGREGATED_KEY,
            generate_content_config=GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=8192,
                response_mime_type="application/json"
            ),
            **kwargs,
        )


def create_source_gathering_workflow(
    model: Union[str, BaseLlm] = "gemini-3.8-flash",
    timeline: Optional[List[Dict[str, Any]]] = None,
) -> SequentialAgent:
    """
    Creates a SequentialAgent with ParallelAgent for source gathering.

    Args:
        model: Gemini model to use
        timeline: Optional list that collects start/finish times for every agent

    Returns:
        SequentialAgent configured for parallel source gathering
    """
    callbacks = timing_callbacks(timeline)

    # Create specialized search agents
    web_search = WebSearchAgent(model=model, **callbacks)
    arxiv_search = ArxivSearchAgent(model=model, **callbacks)
    scholar_search = ScholarSearchAgent(model=model, **callbacks)
    aggregator = SourceAggregatorAgent(model=model, **callbacks)

    # Fan-out: all three searches run at the same time
    parallel_searches = ParallelAgent(
        name="parallel_source_searches",
        sub_agents=[web_search, arxiv_search, scholar_search],
        description="Runs web, arXiv and Google Scholar searches concurrently (fan-out).",
    )

    # Fan-in: the parallel stage first, then the aggregator combines the results
    source_gathering_workflow = SequentialAgent(
        name="source_gathering_workflow",
        sub_agents=[parallel_searches, aggregator],
        description="Fan-out with the parallel searches, then fan-in with the aggregator.",
    )

    return source_gathering_workflow


def check_overlap(timeline: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Did the three searches overlap, and did the aggregator wait for all of them?"""
    search_names = ["web_search", "arxiv_search", "scholar_search"]
    starts = {e["agent"]: e["at"] for e in timeline if e["event"] == "start"}
    ends = {e["agent"]: e["at"] for e in timeline if e["event"] == "end"}
    if not all(name in starts and name in ends for name in search_names):
        return {"searches_overlapped": False, "aggregator_after_all_searches": False}
    latest_start = max(starts[name] for name in search_names)
    earliest_end = min(ends[name] for name in search_names)
    latest_end = max(ends[name] for name in search_names)
    aggregator_start = starts.get("source_aggregator")
    return {
        "searches_overlapped": latest_start < earliest_end,
        "aggregator_after_all_searches": bool(aggregator_start and aggregator_start >= latest_end),
    }


async def execute_source_gathering(
    client: genai.Client,
    query: str,
    model: str = "gemini-3.8-flash"
) -> Dict[str, Any]:
    """
    Execute the source gathering workflow with ADK's ``Runner``.

    ``SequentialAgent`` runs the ``ParallelAgent`` first, then the aggregator.
    The three searches make non-blocking model calls, so ADK schedules them
    concurrently and the logged timestamps overlap.

    Args:
        client: Configured genai.Client
        query: Research query
        model: Gemini model name

    Returns:
        Dictionary with aggregated sources
    """
    print(f"\n Source Gathering: {query[:60]}...")
    print(f"   Pattern: ADK ParallelAgent + SequentialAgent")

    timeline: List[Dict[str, Any]] = []
    workflow = create_source_gathering_workflow(model=model, timeline=timeline)
    bind_client(workflow, client)

    parallel_stage = workflow.sub_agents[0]  # ParallelAgent
    aggregator = workflow.sub_agents[1]      # SourceAggregatorAgent

    print(f"   Created SequentialAgent: {workflow.name}")
    print(f"   Type: {type(workflow).__name__}")
    print(f"   Sub-agents: {len(workflow.sub_agents)}")
    print(f"   Stage 1 (ParallelAgent): {parallel_stage.name}")
    print(f"      → Type: {type(parallel_stage).__name__}")
    print(f"      → Sub-agents: {len(parallel_stage.sub_agents)} parallel searches")
    print(f"   Stage 2 (Aggregator): {aggregator.name}")
    print(f"\n   Executing with ADK Runner + InMemorySessionService (runner.run_async)...")
    print(f"\n   Stage 1: ParallelAgent (fan-out)")

    run = await run_adk(workflow, query, state={"query": query})

    search_results = _search_payloads(run.state)
    for result, name in zip(search_results, ("web_search", "arxiv_search", "scholar_search")):
        print(f"      ✓ {name}: Found {result.get('total_found', 0)} sources")

    print(f"\n   Stage 2: Aggregator (fan-in)")
    aggregated = parse_json(run.state.get(AGGREGATED_KEY))
    if aggregated is None:
        total = sum(r.get('total_found', 0) for r in search_results)
        aggregated = {
            'total_sources': total,
            'unique_sources': total,
            'top_sources': [],
            'sources_by_type': {'web': 0, 'arxiv': 0, 'scholar': 0},
            'aggregation_summary': 'Aggregation failed - JSON parse error',
        }
    aggregated['_metadata'] = {
        'agent': aggregator.name,
        'execution': 'adk_runner',
        'input_sources': len(search_results),
    }

    print(f"      ✓ Total: {aggregated.get('total_sources', 0)} sources")
    print(f"      ✓ Unique: {aggregated.get('unique_sources', 0)} sources")
    print(f"      ✓ Top sources: {len(aggregated.get('top_sources', []))}")

    overlap = check_overlap(timeline)
    print(f"\n   Concurrency check (from the timestamps above):")
    print(f"      ✓ Searches overlapped in time: {overlap['searches_overlapped']}")
    print(f"      ✓ Aggregator started after all 3 searches finished: "
          f"{overlap['aggregator_after_all_searches']}")
    print(f"   ✅ Workflow execution completed")

    return {
        'query': query,
        'raw_searches': search_results,
        'aggregated_sources': aggregated,
        'timeline': timeline,
        'concurrency': overlap,
        'workflow': workflow,  # The actual SequentialAgent object that ADK ran
        'parallel_agent': parallel_stage,  # The actual ParallelAgent object
        'pattern': 'ADK ParallelAgent + SequentialAgent',
        'execution_mode': 'adk_runner'
    }
