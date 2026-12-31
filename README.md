# AI Research Assistant with Multi-Agent Workflows

A hands-on project demonstrating **agentic AI workflow patterns** using **Google's Agent Development Kit (ADK)**.

Udacity Google Agentic AI Engineer Nanodegree, Course 2 project (Agentic Workflows with Google ADK).

## Custom research query

This project was run against a custom query, not the default quantum computing example:

> How do forward deployed engineers secure AI agents in production environments?

The report from that run is `research_report.md`. The full console output is `sample_run.log`.

## What the workflow does

`python main.py` runs seven stages in order and writes `research_report.md`:

| Stage | What happens | Where it lives |
| --- | --- | --- |
| 1. Domain Classification | An `LlmAgent` router sorts the query into a domain and prints a confidence score | `agents/router.py` |
| 2. Source Gathering | A `ParallelAgent` runs web, arXiv and Google Scholar searches at the same time, then an aggregator combines them | `agents/source_gatherer.py` |
| 3. Research Refinement | A `LoopAgent` cycles a researcher (generator) and a critic (validator) until the critic approves and the quality score reaches `QUALITY_THRESHOLD` (default 0.90) or `max_iterations` is reached | `agents/researcher.py` |
| 4. Fact Checking | Claims are marked verified or questionable | `agents/other_agents.py` |
| 5. Synthesis | Findings become an executive summary, insights and themes | `agents/other_agents.py` |
| 6. Citation Generation | Sources are formatted into a bibliography | `agents/other_agents.py` |
| 7. Performance Evaluation | A `PerformanceEvaluator` records quality, sources, iterations, fact checks and citations, then reports a score, health status and bottlenecks | `agents/orchestrator.py`, `agents/evaluator.py` |

The model-backed stages run through ADK `Runner` and `InMemorySessionService`. ADK executes the composed `SequentialAgent`, `ParallelAgent`, and `LoopAgent` objects. Each `LlmAgent` writes its result to session state or produces an event consumed by the next stage. The `ClientLlm` adapter uses `genai.Client.aio` for nonblocking model calls. Performance evaluation is a deterministic Python calculation.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then set one of these in `.env`:

- `GOOGLE_API_KEY`: a Gemini API key. This is the simplest route.
- `PROJECT_ID` and `LOCATION` (with Vertex AI access for that project) to use Vertex AI Gemini.

`MODEL_NAME` defaults to `gemini-3.8-flash`. `MAX_ITERATIONS` (default 3) caps the research loop. `QUALITY_THRESHOLD` defaults to 0.90 and is used in both the critic prompt and its stop condition.

## Run

```bash
python main.py
```

To research a different topic, set the query first:

```bash
export RESEARCH_QUERY="What are the smartest birds on the planet?"
python main.py
```

The report is saved to `research_report.md`. The console shows every agent object created (`Type: LoopAgent`, `Type: ParallelAgent`, `Type: SequentialAgent`), each researcher and critic cycle with its quality score, and the performance summary at the end.

The ADK model adapter retries transient 503/429 responses with bounded asynchronous backoff. Authentication, initialization, and workflow errors fail the command with a nonzero exit status instead of appearing successful.

## Tests

```bash
pip install pytest
python -m pytest
```

The 18 tests run actual ADK orchestration with controlled model responses. They check source handoff through every refinement cycle, revisions, genuine early approval, the iteration cap, router repetition, report content and stage order. A separate asynchronous-client test uses a barrier that cannot finish unless all three search branches overlap, and checks that aggregation follows all three. Failure tests ensure the CLI cannot report success or save a report after an authentication or workflow error. These tests validate execution mechanics, not factual accuracy of model-generated references.

## Run notes

The retained live run was captured on December 31, 2026, using `python main.py`, the configured Vertex AI account, and `gemini-3.8-flash`. `sample_run.log` is the console capture, with only the project ID and local report path redacted. `research_report.md` is the generated report.

- The same query was classified twice as `computer_science`, each with 0.95 confidence.
- All three source branches started between 09:38:13.708 and 09:38:13.723. Their completion times overlap, and the aggregator started at 09:38:30.265, after the final branch finished at 09:38:30.264.
- ADK ran two Researcher → Critic cycles. The first critic requested revision with score 0.74; the second approved with score 0.96 and ended the loop through ADK's escalation signal.
- Stage 2 handed 15 ranked records to research session state. The workflow found 19 candidate sources, formatted 10 citations, and completed all seven stages in 143.07 seconds before printing success.
- Performance score was 0.96 with `excellent` health. This is the critic-based metric, not independent confirmation of the report's factual accuracy.
- The three search agents generate candidate references using Gemini. They do not query actual web, arXiv or Scholar APIs. The fact checker flags some synthetic references and uncertain quantitative claims. The report and bibliography demonstrate orchestration and formatting, and require independent source verification before substantive use.
- The earlier Gemini API free-tier run is retained in `sample_run-apikey-version.log` as historical evidence.

## Review corrections

| Reviewer request | Implementation and evidence |
| --- | --- |
| Execute real concurrent source gathering | `agents/source_gatherer.py` runs `source_gathering_workflow` through ADK; `agents/adk_runtime.py` awaits the async client. Branch timestamps and aggregator barrier are in `sample_run.log`. |
| Execute the refinement loop through ADK | `agents/researcher.py` runs `research_refinement_loop`; iteration history comes from actual ADK events and the final answer from session state. The live log captures scores 0.74 and 0.96. |
| Repeat identical routing input | Stage 1 makes two independent configured-model runs and prints both domain and confidence values. |
| Pass sources through the workflow and complete Stage 7 before success | Source records seed research session state; the final answer and source evidence reach fact checking. Monitoring runs before the completion message. |
| Put ADK objects on the `python main.py` execution path | The entry point calls the orchestrator, which awaits ADK-managed gathering and refinement. Offline tests exercise that same path with controlled clients. |

The passing monitoring and custom-query report features are preserved. The later local review added asynchronous-path and failure-case checks, aligned the critic prompt with the configured threshold, and corrected execution descriptions. The retained live run predates those small changes; the final code has been verified locally with 18 tests. Udacity has not yet re-reviewed these corrections.

## Project layout

```
main.py                     Entry point: builds the client and runs the workflow
agents/orchestrator.py      The 7 stage workflow and the report generator
agents/router.py            Domain classifier router (temperature 0.3, JSON output)
agents/source_gatherer.py   Web, arXiv and Scholar search agents, aggregator, fan-out and fan-in
agents/researcher.py        Researcher and critic, and the LoopAgent that cycles them
agents/other_agents.py      Fact checking, synthesis and citation agents
agents/evaluator.py         PerformanceMetrics and PerformanceEvaluator
utils/config.py             Environment settings
tests/test_workflow.py      ADK integration and error checks with controlled clients
.env.example                Settings template
research_report.md          Report from the custom query run
sample_run.log              Captured corrected workflow run (Vertex AI)
sample_run-apikey-version.log  Console output of the earlier Gemini API free tier run
```
