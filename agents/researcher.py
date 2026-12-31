import json
from typing import Dict, Any, List, Optional, Union

from google import genai
from google.adk.agents import LlmAgent, LoopAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm
from google.genai.types import GenerateContentConfig

from agents.adk_runtime import (
    as_llm,
    bind_client,
    event_text,
    parse_json,
    run_adk,
    timing_callbacks,
)

# Session-state keys shared by the loop. ADK writes each agent's answer to its
# output_key, so the critic sees the researcher's draft and the researcher sees the
# critic's feedback on the next pass.
ANSWER_KEY = "research_answer"
EVALUATION_KEY = "critic_evaluation"

RESEARCHER_INSTRUCTION = """You are a research assistant that answers questions accurately and thoroughly.

Your role:
1. Answer the research question clearly and comprehensively
2. If you receive feedback from the critic, improve your previous answer addressing every concern
3. Ground every major claim in the numbered source pool you are given, citing it as [1], [2] and so on
4. Include 3-5 key points with supporting details
5. Mention relevant sources or areas of research

Output format (JSON):
{
  "answer": "Your comprehensive answer here with evidence, reasoning and [n] source citations",
  "key_points": ["point1 with evidence", "point2 with evidence", "point3 with evidence"],
  "sources_mentioned": ["source1", "source2", "source3"],
  "confidence": "high/medium/low",
  "iteration_notes": "What you improved this iteration (if applicable)"
}

Focus on accuracy, clarity, and continuous improvement. Each iteration should show measurable progress."""

CRITIC_INSTRUCTION = """You are a strict research quality critic that evaluates answers.

Your role:
1. Evaluate the answer for accuracy, completeness, and clarity
2. Assign a quality level: excellent, good, needs_improvement, or poor
3. Provide specific, actionable feedback for improvement
4. Decide if answer is good enough to stop, or needs another iteration
5. Calculate a quality score (0-1) based on your assessment

An answer only reaches "excellent" when ALL of these are true:
- Claims cite the numbered source pool and draw on web, arXiv and Google Scholar sources, not just one channel
- At least two concrete trade-offs are compared with numbers or measurable criteria
- Every risk or failure mode comes with a specific mitigation
- The answer states its limits or what it could not verify

Quality criteria:
- Excellent (0.90-1.00): Meets every point above, accurate, well-structured, comprehensive evidence
- Good (0.80-0.89): Accurate and complete but misses one of the points above
- Needs Improvement (0.50-0.79): Missing key points, thin source attribution, or no quantified trade-offs
- Poor (0.00-0.49): Incomplete, unclear, or potentially inaccurate

Output format (JSON):
{
  "quality": "excellent/good/needs_improvement/poor",
  "quality_score": 0.85,
  "feedback": "Specific, actionable feedback for the next revision",
  "strengths": ["strength1", "strength2"],
  "weaknesses": ["weakness1", "weakness2"],
  "should_stop": true/false,
  "reasoning": "Why to stop or continue"
}

Set should_stop=true ONLY if quality_score >= {quality_threshold}.
Otherwise set should_stop=false and name exactly what the next draft must add."""


def compact_sources(sources: Optional[Dict[str, Any]], limit: int = 15) -> Dict[str, Any]:
    """Shrink the Stage 2 result to what the researcher needs in its prompt."""
    if not sources:
        return {}
    aggregated = sources.get("aggregated_sources", sources)
    top = list(aggregated.get("top_sources") or [])
    if not top:
        # Fall back to the raw search results when aggregation returned no ranked list
        for search in sources.get("raw_searches", []):
            for item in (search.get("results") or search.get("papers") or []):
                top.append({
                    "title": item.get("title", "Untitled"),
                    "type": search.get("source_type", "web"),
                    "url": item.get("url", ""),
                    "snippet": item.get("snippet") or item.get("abstract", ""),
                })
    return {
        "top_sources": top[:limit],
        "total_sources": aggregated.get("total_sources", len(top)),
        "sources_by_type": aggregated.get("sources_by_type", {}),
    }


def format_source_pool(pool: Dict[str, Any]) -> str:
    lines = []
    for number, source in enumerate(pool.get("top_sources", []), 1):
        kind = source.get("type", "web")
        title = source.get("title", "Untitled")
        url = source.get("url", "")
        snippet = str(source.get("snippet", ""))[:160]
        lines.append(f"[{number}] ({kind}) {title} {url} {snippet}".strip())
    return "\n".join(lines)


def _researcher_instruction(context: ReadonlyContext) -> str:
    """Researcher prompt built from session state: sources, previous draft, critic feedback."""
    state = context.state
    parts = [RESEARCHER_INSTRUCTION]

    pool = state.get("sources")
    if pool:
        parts.append(
            "Source pool gathered in Stage 2 (cite as [n], and use web, arXiv and Scholar "
            "sources where they fit):\n" + format_source_pool(pool)
        )

    previous = state.get(ANSWER_KEY)
    feedback = state.get(EVALUATION_KEY)
    if previous and feedback:
        parts.append(
            "This is a revision. Your previous draft was:\n" + str(previous)
            + "\n\nThe critic's evaluation of that draft was:\n" + str(feedback)
            + "\n\nWrite an improved answer that fixes every weakness the critic named."
        )

    parts.append(f"Research question: {state.get('query', '')}")
    return "\n\n".join(parts)


def _critic_instruction(context: ReadonlyContext) -> str:
    state = context.state
    answer = parse_json(state.get(ANSWER_KEY)) or {"answer": str(state.get(ANSWER_KEY, ""))}
    return (
        CRITIC_INSTRUCTION.replace("{quality_threshold}", f"{state.get('quality_threshold', 0.8):.2f}") + "\n\n"
        f"Please evaluate this research answer:\n\n"
        f"Question: {state.get('query', '')}\n\n"
        f"Answer: {answer.get('answer', 'No answer provided')}\n"
        f"Key Points: {json.dumps(answer.get('key_points', []))}\n"
        f"Confidence: {answer.get('confidence', 'unknown')}"
    )


class ResearcherAgent(LlmAgent):
    """
    Generator agent: Answers research questions or refines based on feedback.

    """

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash", **kwargs):
        """Initialize the researcher agent.

        Args:
            model: Gemini model name
        """
        super().__init__(
            name="researcher",
            model=as_llm(model),
            instruction=_researcher_instruction,
            include_contents="none",
            output_key=ANSWER_KEY,
            generate_content_config=GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=8192,
                response_mime_type="application/json"
            ),
            **kwargs,
        )


class ResearchCriticAgent(LlmAgent):
    """
    Validator agent: Evaluates answer quality and provides feedback.

    When the critic approves an answer, it ends the ``LoopAgent`` by marking its
    final event with ``EventActions(escalate=True)``, which is ADK's stop signal.
    """

    quality_threshold: float = 0.8

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash",
                 quality_threshold: float = 0.8, **kwargs):
        """Initialize the critic agent.

        Args:
            model: Gemini model name
            quality_threshold: Score the answer must reach before the loop may stop
        """
        super().__init__(
            name="critic",
            model=as_llm(model),
            instruction=_critic_instruction,
            include_contents="none",
            output_key=EVALUATION_KEY,
            quality_threshold=quality_threshold,
            generate_content_config=GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=8192,
                response_mime_type="application/json"
            ),
            **kwargs,
        )

    def approves(self, evaluation: Dict[str, Any]) -> bool:
        """True when the critic says stop and the score really clears the threshold."""
        try:
            score = float(evaluation.get("quality_score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        return bool(evaluation.get("should_stop")) and score >= self.quality_threshold

    async def _run_async_impl(self, ctx):
        async for event in super()._run_async_impl(ctx):
            if event.author == self.name and event.is_final_response():
                evaluation = parse_json(event_text(event)) or {}
                if self.approves(evaluation):
                    event.actions.escalate = True  # ends the LoopAgent
            yield event


def create_research_loop_agent(model: Union[str, BaseLlm] = "gemini-3.8-flash",
                                max_iterations: int = 3,
                                quality_threshold: float = 0.8,
                                timeline: Optional[List[Dict[str, Any]]] = None) -> LoopAgent:
    """
    Creates a LoopAgent for iterative research refinement.

    Args:
        model: Gemini model to use
        max_iterations: Maximum loop iterations (safety limit)
        quality_threshold: Score the critic needs to approve an answer
        timeline: Optional list that collects start/finish times for every agent

    Returns:
        LoopAgent configured for research refinement
    """
    callbacks = timing_callbacks(timeline)

    # Generator (drafts and improves the answer) and validator (scores it)
    researcher = ResearcherAgent(model=model, **callbacks)
    critic = ResearchCriticAgent(model=model, quality_threshold=quality_threshold, **callbacks)

    # Generator-validator loop: researcher first, critic second, capped at max_iterations
    refinement_loop = LoopAgent(
        name="research_refinement_loop",
        sub_agents=[researcher, critic],
        max_iterations=max_iterations,
        description=(
            "Iterative refinement loop. The researcher generates an answer, "
            "the critic scores it, and the loop repeats until quality is high enough."
        ),
    )

    return refinement_loop


async def execute_research_loop(
    client: genai.Client,
    query: str,
    max_iterations: int = 3,
    model: str = "gemini-3.8-flash",
    sources: Optional[Dict[str, Any]] = None,
    quality_threshold: float = 0.8,
) -> Dict[str, Any]:
    """
    Execute iterative research refinement with ADK's ``LoopAgent`` and ``Runner``.

    The Stage 2 ``sources`` are seeded into the ADK session state, so the researcher
    sees them from the first iteration through every revision.

    Args:
        client: Configured genai.Client
        query: Research question
        max_iterations: Maximum loop iterations
        model: Gemini model name
        sources: Stage 2 source gathering result
        quality_threshold: Score the critic needs to approve an answer

    Returns:
        Dictionary with final answer and iteration history
    """
    print(f"\n Research Loop: {query[:60]}...")
    print(f"   Max Iterations: {max_iterations}")

    timeline: List[Dict[str, Any]] = []
    loop_agent = create_research_loop_agent(
        model=model,
        max_iterations=max_iterations,
        quality_threshold=quality_threshold,
        timeline=timeline,
    )
    bind_client(loop_agent, client)

    print(f"   Created LoopAgent: {loop_agent.name}")
    print(f"   Type: {type(loop_agent).__name__}")
    print(f"   Sub-agents: {len(loop_agent.sub_agents)} (researcher + critic)")

    source_pool = compact_sources(sources)
    print(f"   Sources handed from Stage 2 into the session state: "
          f"{len(source_pool.get('top_sources', []))}")

    print(f"\n   🔄 Executing LoopAgent with ADK Runner + InMemorySessionService (runner.run_async)...")

    iteration_history: List[Dict[str, Any]] = []
    current = {"iteration": 0, "answer": None}

    def on_event(event):
        """Print each researcher and critic result as ADK produces it."""
        if not event.is_final_response():
            return
        if event.author == "researcher":
            current["iteration"] += 1
            answer = parse_json(event_text(event)) or {
                "answer": event_text(event), "key_points": [], "sources_mentioned": [],
                "confidence": "low", "iteration_notes": "JSON parsing failed",
            }
            current["answer"] = answer
            print(f"\n   Iteration {current['iteration']}/{max_iterations}")
            print(f"      ✓ Answer generated (confidence: {answer.get('confidence', 'unknown')})")
        elif event.author == "critic":
            evaluation = parse_json(event_text(event)) or {
                "quality": "needs_improvement", "quality_score": 0.5,
                "feedback": "Unable to parse evaluation", "strengths": [],
                "weaknesses": ["Evaluation failed"], "should_stop": False,
                "reasoning": "JSON parsing failed",
            }
            try:
                quality_score = float(evaluation.get("quality_score", 0.5))
            except (TypeError, ValueError):
                quality_score = 0.5
            stop = bool(event.actions.escalate)
            iteration_history.append({
                "iteration": current["iteration"],
                "answer": current["answer"],
                "evaluation": evaluation,
                "should_stop": stop,
            })
            print(f"      ✓ Quality: {evaluation.get('quality', 'unknown')} (score: {quality_score:.2f})")
            if stop:
                print(f"      Quality threshold met - ADK LoopAgent terminated by escalate=True")
            else:
                print(f"      Quality below threshold ({quality_threshold:.2f}) - Continue refining...")
                if current["iteration"] < max_iterations:
                    print(f"      Feedback: {str(evaluation.get('feedback', 'No feedback'))[:80]}...")

    run = await run_adk(
        loop_agent,
        query,
        state={"query": query, "sources": source_pool, "quality_threshold": quality_threshold},
        on_event=on_event,
    )

    final_answer = parse_json(run.state.get(ANSWER_KEY)) or (
        iteration_history[-1]["answer"] if iteration_history else {}
    )
    if iteration_history and not iteration_history[-1]["should_stop"]:
        print(f"\n   Max iterations reached - Returning best attempt")

    print(f"   LoopAgent execution completed ({len(iteration_history)} iterations)")

    return {
        'query': query,
        'final_answer': final_answer,
        'iterations_run': len(iteration_history),
        'iteration_history': iteration_history,
        'sources_used': len(source_pool.get('top_sources', [])),
        'timeline': timeline,
        'loop_agent': loop_agent,  # The actual LoopAgent object that ADK ran
        'pattern': 'ADK LoopAgent',
        'execution_mode': 'adk_runner'
    }
