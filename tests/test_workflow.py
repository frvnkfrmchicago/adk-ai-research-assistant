"""Rubric checks for the AI Research Assistant workflow, run against a fake Gemini client.

Each test exercises the same code path that ``python main.py`` runs, with the model
replaced by canned JSON so the workflow can be verified without API access.
"""

import asyncio
import io
import json
import re
import threading
import time
from contextlib import redirect_stdout

import pytest
from google.adk.agents import LoopAgent, ParallelAgent, SequentialAgent
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from agents import adk_runtime
from agents.adk_runtime import ClientLlm
from agents.evaluator import PerformanceEvaluator
from agents.orchestrator import execute_research_workflow, generate_research_report
from agents.researcher import ResearchCriticAgent, create_research_loop_agent, execute_research_loop
from agents.router import DomainClassifierAgent, check_routing_determinism, route_query
from agents.source_gatherer import create_source_gathering_workflow, execute_source_gathering

QUERY = "How do forward deployed engineers secure AI agents in production environments?"


class FakeResponse:
    def __init__(self, payload):
        self.text = json.dumps(payload)


SEARCH_MARKERS = (
    "Generate realistic web search results",
    "Generate realistic arXiv papers",
    "Generate realistic Google Scholar results",
)


def flatten(contents, config) -> str:
    """System instruction plus conversation text, the way the model would read it."""
    parts = []
    system = getattr(config, "system_instruction", None)
    if system:
        parts.append(system if isinstance(system, str) else str(system))
    if isinstance(contents, str):
        parts.append(contents)
    else:
        for content in contents or []:
            parts.extend(part.text or "" for part in (content.parts or []))
    return "\n".join(parts)


class FakeModels:
    """Returns canned JSON based on which agent is asking.

    Search calls take 0.3 seconds, so overlapping ParallelAgent branches are visible
    in the recorded start and end times.
    """

    calls: list = []
    search_windows: list = []
    critic_calls = 0
    lock = threading.Lock()

    def generate_content(self, model, contents, config):
        prompt = flatten(contents, config)
        with FakeModels.lock:
            FakeModels.calls.append({"model": model, "prompt": prompt, "config": config})
        if any(marker in prompt for marker in SEARCH_MARKERS):
            started = time.perf_counter()
            time.sleep(0.3)
            with FakeModels.lock:
                FakeModels.search_windows.append((started, time.perf_counter()))
        if "Generate realistic web search results" in prompt:
            payload = {"results": [{"title": "Web source", "url": "https://example.com", "relevance": 0.9}],
                       "total_found": 2}
        elif "Generate realistic arXiv papers" in prompt:
            payload = {"papers": [{"title": "arXiv paper", "id": "2401.00001"}], "total_found": 3}
        elif "Generate realistic Google Scholar results" in prompt:
            payload = {"results": [{"title": "Scholar paper", "citations": 40}], "total_found": 4}
        elif "Please aggregate these search results" in prompt:
            payload = {"total_sources": 9, "unique_sources": 8,
                       "top_sources": [{"title": "Top ranked source", "type": "web", "url": "https://example.com/top",
                                        "snippet": "Most relevant", "score": 0.9}],
                       "sources_by_type": {"web": 2, "arxiv": 3, "scholar": 4},
                       "aggregation_summary": "Combined all three searches"}
        elif "Classify this research query" in prompt:
            payload = {"domain": "computer_science", "confidence": 0.95, "complexity": "moderate",
                       "reasoning": "Agent security is a software topic",
                       "alternative_domains": ["engineering"], "recommended_sources": ["web", "arxiv"],
                       "specialist_agent": "computer_science_specialist"}
        elif "Please evaluate this research answer" in prompt:
            with FakeModels.lock:
                FakeModels.critic_calls += 1
                first = FakeModels.critic_calls == 1
            # First pass is too low, the second pass clears the quality threshold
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
    FakeModels.search_windows = []
    FakeModels.critic_calls = 0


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
    routed = asyncio.run(route_query(FakeClient(), QUERY))
    assert routed["domain"] == "computer_science"
    assert routed["route"]["agent"] == "computer_science_specialist"
    assert routed["_metadata"]["execution"] == "adk_runner"


def test_router_runs_twice_through_adk_and_compares_results():
    runs, consistent = asyncio.run(check_routing_determinism(FakeClient(), QUERY, runs=2))
    assert len(runs) == 2
    assert consistent is True
    classifier_calls = [c for c in FakeModels.calls if "Classify this research query" in c["prompt"]]
    assert len(classifier_calls) == 2
    assert all(c["config"].temperature == 0.3 for c in classifier_calls)


def test_there_is_a_single_domain_classifier_class():
    from agents import other_agents, router
    assert other_agents.DomainClassifierAgent is router.DomainClassifierAgent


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
    assert results["stage_3_research"]["execution_mode"] == "adk_runner"
    assert "ADK LoopAgent terminated by escalate=True" in output

    # All three searches started, overlapped, and finished before aggregation began
    for name in ("web_search", "arxiv_search", "scholar_search"):
        assert f"{name} started" in output and f"{name} finished" in output
    assert "Searches overlapped in time: True" in output
    assert "Aggregator started after all 3 searches finished: True" in output
    assert re.search(r"\[\d\d:\d\d:\d\d\.\d{3}\] → web_search started", output)

    # Stage 1 classified the same query twice and compared the runs
    assert "Router run 1:" in output and "Router run 2:" in output
    assert "Router consistent across runs: True" in output

    # Classification is printed with a confidence score
    assert "✓ Domain: computer_science" in output
    assert re.search(r"✓ Confidence: \d\.\d\d", output)

    # The completion banner prints only after Stage 7 has finished
    assert "All 7 stages executed successfully" in output
    assert output.index("STAGE 7: Performance Evaluation") < output.index("Health Status:")
    assert output.index("Health Status:") < output.index("WORKFLOW COMPLETED")
    assert output.index("WORKFLOW COMPLETED") < output.index("All 7 stages executed successfully")

    # Stage 7 records metrics and a performance summary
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


def test_parallel_searches_overlap_in_time():
    with redirect_stdout(io.StringIO()):
        results = asyncio.run(execute_source_gathering(client=FakeClient(), query=QUERY))
    assert results["execution_mode"] == "adk_runner"
    assert results["concurrency"] == {"searches_overlapped": True, "aggregator_after_all_searches": True}

    # Three 0.3 second searches that really overlap, so their windows share a moment in time
    assert len(FakeModels.search_windows) == 3
    latest_start = max(start for start, _ in FakeModels.search_windows)
    earliest_end = min(end for _, end in FakeModels.search_windows)
    assert latest_start < earliest_end

    # The aggregator prompt was built from the three searches' session-state output
    aggregator_prompt = next(c["prompt"] for c in FakeModels.calls if "Please aggregate" in c["prompt"])
    assert "Web source" in aggregator_prompt
    assert "arXiv paper" in aggregator_prompt
    assert "Scholar paper" in aggregator_prompt


def test_stage_2_sources_reach_the_stage_3_researcher_in_every_iteration():
    _, results = run_workflow()
    researcher_prompts = [c["prompt"] for c in FakeModels.calls if "Source pool gathered in Stage 2" in c["prompt"]]
    assert len(researcher_prompts) == 2  # one per iteration
    assert all("Top ranked source" in prompt for prompt in researcher_prompts)
    assert results["stage_3_research"]["sources_used"] == 1
    # The second draft is a revision that carries the critic's feedback
    assert "Add evidence" in researcher_prompts[1] and "Add evidence" not in researcher_prompts[0]


def test_fact_check_receives_final_answer_and_sources():
    run_workflow()
    fact_prompt = next(c["prompt"] for c in FakeModels.calls if "Please fact-check this research answer" in c["prompt"])
    assert "A thorough answer with evidence." in fact_prompt
    assert "Top ranked source" in fact_prompt


def test_loop_stops_at_max_iterations_when_the_critic_never_approves():
    class StubbornModels(FakeModels):
        def generate_content(self, model, contents, config):
            prompt = flatten(contents, config)
            if "Please evaluate this research answer" in prompt:
                return FakeResponse({"quality": "needs_improvement", "quality_score": 0.6, "feedback": "More",
                                     "strengths": [], "weaknesses": ["Thin"], "should_stop": False,
                                     "reasoning": "Not yet"})
            return super().generate_content(model, contents, config)

    client = FakeClient()
    client.models = StubbornModels()
    with redirect_stdout(io.StringIO()):
        research = asyncio.run(execute_research_loop(client, QUERY, max_iterations=3))
    assert research["iterations_run"] == 3
    assert research["iteration_history"][-1]["should_stop"] is False


def test_critic_cannot_stop_below_the_quality_threshold():
    critic = ResearchCriticAgent(quality_threshold=0.9)
    assert critic.approves({"should_stop": True, "quality_score": 0.95})
    assert not critic.approves({"should_stop": True, "quality_score": 0.85})
    assert not critic.approves({"should_stop": False, "quality_score": 0.95})


def test_model_adapter_waits_out_transient_errors(monkeypatch):
    sleeps = []

    async def no_wait(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(adk_runtime.asyncio, "sleep", no_wait)

    class BusyModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, *args, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise RuntimeError("503 UNAVAILABLE: The model is currently overloaded. Please try again later.")
            return FakeResponse({"answer": "ok"})

    busy = BusyModels()
    llm = ClientLlm(model="m", client=type("C", (), {"models": busy})(), max_attempts=5)
    request = LlmRequest(model="m", contents=[types.Content(role="user", parts=[types.Part(text="hi")])])

    async def first_response():
        async for response in llm.generate_content_async(request):
            return response

    response = asyncio.run(first_response())
    assert response.content.parts[0].text == '{"answer": "ok"}'
    assert busy.calls == 3
    assert len(sleeps) == 2

    class BrokenModels:
        def generate_content(self, *args, **kwargs):
            raise ValueError("400 INVALID_ARGUMENT: bad request")

    llm.client = type("C", (), {"models": BrokenModels()})()
    with pytest.raises(ValueError):
        asyncio.run(first_response())


def test_async_model_interface_runs_parallel_branches_through_adk():
    """Production uses client.aio, so exercise it with a barrier, not sleep timing."""
    active = set()
    completed = set()
    all_started = asyncio.Event()

    class AsyncModels:
        async def generate_content(self, model, contents, config):
            prompt = flatten(contents, config)
            marker = next((m for m in SEARCH_MARKERS if m in prompt), None)
            if marker:
                active.add(marker)
                if len(active) == 3:
                    all_started.set()
                await asyncio.wait_for(all_started.wait(), timeout=2)
                completed.add(marker)
                return FakeResponse({"results": [{"title": "Candidate source"}], "total_found": 1})
            assert len(completed) == 3, "Aggregator must wait for every branch"
            return FakeResponse({"total_sources": 3, "unique_sources": 3,
                                 "top_sources": [{"title": "Combined evidence"}]})

    class SyncMustNotRun:
        def generate_content(self, **kwargs):
            raise AssertionError("The live async interface must be preferred")

    client = type("AsyncClient", (), {
        "aio": type("Aio", (), {"models": AsyncModels()})(),
        "models": SyncMustNotRun(),
    })()
    with redirect_stdout(io.StringIO()):
        result = asyncio.run(execute_source_gathering(client, QUERY))
    assert result["aggregated_sources"]["total_sources"] == 3
    assert result["concurrency"]["aggregator_after_all_searches"] is True


def test_loop_honors_genuine_first_cycle_approval():
    class ApprovedModels(FakeModels):
        def generate_content(self, model, contents, config):
            if "Please evaluate this research answer" in flatten(contents, config):
                return FakeResponse({"quality": "excellent", "quality_score": 0.95,
                                     "feedback": "Complete", "should_stop": True})
            return super().generate_content(model, contents, config)

    client = FakeClient()
    client.models = ApprovedModels()
    with redirect_stdout(io.StringIO()):
        result = asyncio.run(execute_research_loop(client, QUERY, max_iterations=3))
    assert result["iterations_run"] == 1
    assert result["iteration_history"][0]["should_stop"] is True


def test_main_missing_credentials_fails_instead_of_exiting_successfully(monkeypatch):
    import main as entrypoint
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(entrypoint.config, "project_id", "")
    with pytest.raises(RuntimeError, match="No authentication method"):
        asyncio.run(entrypoint.main())


def test_main_propagates_workflow_failure_and_does_not_save_report(monkeypatch):
    import main as entrypoint
    monkeypatch.setenv("GOOGLE_API_KEY", "test-only-not-a-real-key")
    monkeypatch.setattr(entrypoint.genai, "Client", lambda **kwargs: object())

    async def fail(**kwargs):
        raise RuntimeError("model request failed")

    def unexpected_report(_):
        raise AssertionError("A failed workflow must not produce a report")

    monkeypatch.setattr(entrypoint, "execute_research_workflow", fail)
    monkeypatch.setattr(entrypoint, "generate_research_report", unexpected_report)
    with pytest.raises(RuntimeError, match="model request failed"):
        asyncio.run(entrypoint.main())


def test_critic_prompt_uses_the_configured_approval_threshold():
    class ThresholdModels(FakeModels):
        def generate_content(self, model, contents, config):
            prompt = flatten(contents, config)
            if "Please evaluate this research answer" in prompt:
                assert "quality_score >= 0.80" in prompt
                assert "quality_score >= 0.90" not in prompt
                return FakeResponse({"quality": "good", "quality_score": 0.85,
                                     "feedback": "Meets configured threshold", "should_stop": True})
            return super().generate_content(model, contents, config)

    client = FakeClient()
    client.models = ThresholdModels()
    with redirect_stdout(io.StringIO()):
        result = asyncio.run(execute_research_loop(client, QUERY, quality_threshold=0.8))
    assert result["iterations_run"] == 1
    assert result["iteration_history"][0]["should_stop"] is True
