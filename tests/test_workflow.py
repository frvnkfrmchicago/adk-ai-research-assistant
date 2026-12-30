"""Rubric checks for the AI Research Assistant workflow, run against a fake Gemini client.

Each test exercises the same code path that ``python main.py`` runs, with the model
replaced by canned JSON so the workflow can be verified without API access.
"""

import asyncio
import io
import json
import re
from contextlib import redirect_stdout

import pytest
from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent

from agents.evaluator import PerformanceEvaluator
from agents.orchestrator import execute_research_workflow, generate_research_report
from agents.researcher import create_research_loop_agent
from agents.router import DomainClassifierAgent, route_query
from agents.source_gatherer import create_source_gathering_workflow

QUERY = "How do forward deployed engineers secure AI agents in production environments?"


class FakeResponse:
    def __init__(self, payload):
        self.text = json.dumps(payload)


class FakeModels:
    """Returns canned JSON based on which agent is asking."""

    calls: list = []

    def generate_content(self, model, contents, config):
        FakeModels.calls.append({"model": model, "contents": contents, "config": config})
        prompt = contents if isinstance(contents, str) else json.dumps(contents)
        if "Generate realistic web search results" in prompt:
            payload = {"results": [{"title": "Web source", "url": "https://example.com", "relevance": 0.9}],
                       "total_found": 2}
        elif "Generate realistic arXiv papers" in prompt:
            payload = {"papers": [{"title": "arXiv paper", "id": "2401.00001"}], "total_found": 3}
        elif "Generate realistic Google Scholar results" in prompt:
            payload = {"results": [{"title": "Scholar paper", "citations": 40}], "total_found": 4}
        elif "Please aggregate these search results" in prompt:
            payload = {"total_sources": 9, "unique_sources": 8, "top_sources": [{"title": "Top", "score": 0.9}],
                       "sources_by_type": {"web": 2, "arxiv": 3, "scholar": 4},
                       "aggregation_summary": "Combined all three searches"}
        elif "Classify this research query" in prompt:
            payload = {"domain": "computer_science", "confidence": 0.95, "complexity": "moderate",
                       "reasoning": "Agent security is a software topic",
                       "alternative_domains": ["engineering"], "recommended_sources": ["web", "arxiv"],
                       "specialist_agent": "computer_science_specialist"}
        elif "Please evaluate this research answer" in prompt:
            # First pass is too low, the second pass clears the 0.80 threshold
            first = not any("Please evaluate this research answer" in json.dumps(c["contents"]) for c in FakeModels.calls[:-1])
            if first:
                payload = {"quality": "needs_improvement", "quality_score": 0.7, "feedback": "Add evidence",
                           "strengths": ["Clear"], "weaknesses": ["Thin evidence"], "should_stop": False,
                           "reasoning": "Below threshold"}
            else:
                payload = {"quality": "excellent", "quality_score": 0.92, "feedback": "Complete",
                           "strengths": ["Clear", "Evidence"], "weaknesses": [], "should_stop": True,
                           "reasoning": "Above threshold"}
        elif "Please fact-check this research answer" in prompt:
            payload = {"credibility_score": 0.88, "verified_claims": ["Claim A is supported", "Claim B is supported"],
                       "questionable_claims": ["Claim C needs a second source"]}
        elif "Synthesize these research findings" in prompt:
            payload = {"executive_summary": "Agents need identity, isolation and audit trails.",
                       "synthesis": "Finding one. Finding two. Finding three.",
                       "key_insights": ["Give each agent its own identity", "Check every tool call against a policy"],
                       "themes": ["Identity", "Policy"], "coherence_score": 0.9,
                       "recommendations": ["Start with identity"]}
        elif "Generate citations for these sources" in prompt:
            payload = {"citations": [{"id": 1, "text": "Source one"}], "total_citations": 5,
                       "citation_style": "APA", "bibliography": "Source one. (2026). Example."}
        else:
            payload = {"answer": "A thorough answer with evidence.", "key_points": ["Point one", "Point two"],
                       "sources_mentioned": ["Source one"], "confidence": "high",
                       "iteration_notes": "Improved evidence"}


        return FakeResponse(payload)


class FakeClient:
    def __init__(self):
        self.models = FakeModels()


@pytest.fixture(autouse=True)
def _reset_calls():
    FakeModels.calls = []


def run_workflow():
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        results = asyncio.run(execute_research_workflow(client=FakeClient(), query=QUERY, max_iterations=3))
    return buffer.getvalue(), results


def test_research_loop_is_composed_from_real_adk_agents():
    loop = create_research_loop_agent(max_iterations=3)
    assert isinstance(loop, LoopAgent)
    assert loop.name == "research_refinement_loop"
    assert loop.max_iterations == 3
    assert [a.name for a in loop.sub_agents] == ["researcher", "critic"]


def test_source_gathering_uses_parallel_then_sequential():
    workflow = create_source_gathering_workflow()
    assert isinstance(workflow, SequentialAgent)
    assert workflow.name == "source_gathering_workflow"
    parallel, aggregator = workflow.sub_agents
    assert isinstance(parallel, ParallelAgent)
    assert parallel.name == "parallel_source_searches"
    assert [a.name for a in parallel.sub_agents] == ["web_search", "arxiv_search", "scholar_search"]


def test_router_is_configured_for_consistent_classification():
    classifier = DomainClassifierAgent(model="gemini-3.8-flash")
    assert classifier.name == "domain_classifier"
    assert classifier.generate_content_config.temperature == 0.3
    assert classifier.generate_content_config.response_mime_type == "application/json"
    routed = route_query(FakeClient(), QUERY)
    assert routed["domain"] == "computer_science"
    assert routed["route"]["agent"] == "computer_science_specialist"


def test_full_workflow_meets_the_rubric():
    output, results = run_workflow()

    # Agent objects are the real ADK classes
    assert "Created LoopAgent: research_refinement_loop" in output
    assert "Type: LoopAgent" in output
    assert "Type: ParallelAgent" in output
    assert "Type: SequentialAgent" in output
    assert isinstance(results["stage_3_research"]["loop_agent"], LoopAgent)
    assert isinstance(results["stage_2_sources"]["parallel_agent"], ParallelAgent)

    # The loop ran more than one researcher-critic cycle with quality scores
    assert results["stage_3_research"]["iterations_run"] == 2
    assert output.count("✓ Quality:") == 2

    # All three searches ran before aggregation
    assert "web_search running" in output and "arxiv_search running" in output and "scholar_search running" in output

    # Classification is printed with a confidence score
    assert "✓ Domain: computer_science" in output
    assert re.search(r"✓ Confidence: \d\.\d\d", output)

    # Stage 7 records metrics and a performance summary
    assert "All 7 stages executed successfully" in output
    stage_7 = results["stage_7_performance"]
    assert isinstance(stage_7["evaluator"], PerformanceEvaluator)
    assert stage_7["execution_time"] > 0
    assert stage_7["evaluator"].metrics.queries_processed == 1
    assert stage_7["performance_summary"]["health_status"] in {"excellent", "good", "fair", "needs_improvement"}
    assert "✓ Health Status:" in output


def test_report_has_every_required_section():
    _, results = run_workflow()
    report = generate_research_report(results)
    for section in ("## Executive Summary", "## Research Findings", "## Key Insights",
                    "## Bibliography", "## Methodology"):
        assert section in report
    body = report.split("## Executive Summary")[1].split("**Domain:**")[0]
    assert "Agents need identity" in body


def test_retry_wrapper_waits_out_transient_errors(monkeypatch):
    import main

    monkeypatch.setattr(main.time, "sleep", lambda seconds: None)

    class BusyModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, *args, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("503 UNAVAILABLE: The model is currently overloaded. Please try again later.")
            return FakeResponse({"answer": "ok"})

    busy = BusyModels()
    client = main._RetryClient(type("C", (), {"models": busy})(), attempts=5)
    assert client.models.generate_content(model="m", contents="hi", config=None).text == '{"answer": "ok"}'
    assert busy.calls == 3

    def always_broken(*args, **kwargs):
        raise ValueError("400 INVALID_ARGUMENT: bad request")

    client.models._models.generate_content = always_broken
    with pytest.raises(ValueError):
        client.models.generate_content(model="m", contents="hi", config=None)
