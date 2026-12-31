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
| 3. Research Refinement | A `LoopAgent` cycles a researcher (generator) and a critic (validator) until the quality score passes 0.80 or `max_iterations` is reached | `agents/researcher.py` |
| 4. Fact Checking | Claims are marked verified or questionable | `agents/other_agents.py` |
| 5. Synthesis | Findings become an executive summary, insights and themes | `agents/other_agents.py` |
| 6. Citation Generation | Sources are formatted into a bibliography | `agents/other_agents.py` |
| 7. Performance Evaluation | A `PerformanceEvaluator` records quality, sources, iterations, fact checks and citations, then reports a score, health status and bottlenecks | `agents/orchestrator.py`, `agents/evaluator.py` |

The agents are real `LlmAgent`, `LoopAgent`, `ParallelAgent` and `SequentialAgent` objects. Each stage runs through the agent's own instruction and generation config with a `genai.Client`, so every answer is real Gemini output.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Then set one of these in `.env`:

- `GOOGLE_API_KEY`: a Gemini API key. This is the simplest route.
- `PROJECT_ID` and `LOCATION` (with Vertex AI access for that project) to use Vertex AI Gemini.

`MODEL_NAME` defaults to `gemini-3.8-flash`. `MAX_ITERATIONS` (default 3) caps the research loop.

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

Gemini's free tier sometimes answers 503 or 429 under load. `main.py` wraps the client so those calls wait and retry instead of failing the run.

## Tests

```bash
pip install pytest
python -m pytest
```

The tests run the whole workflow against a fake Gemini client and check the rubric: agent types and names, loop order, fan-out before aggregation, router settings, stage 7 metrics and the required report sections.

## Run notes

From the custom query run on December 30, 2026, inside the Udacity VM Lab, with Vertex AI Gemini through the lab account and `gemini-3.8-flash`:

- The domain router classified the query as `computer_science` with 0.95 confidence.
- The research loop took 1 iteration. The critic scored the first answer 0.94 (excellent), so the loop stopped instead of using all 3.
- Source gathering found 18 sources (6 web, 6 arXiv, 6 Scholar). Fact checking gave a credibility score of 0.88 with 5 verified claims. Citation formatting produced 10 citations in APA style.
- The performance score was 0.94 with health status `excellent`. The one bottleneck reported was slow response time.
- Wall clock time was 136.7 seconds. Vertex AI answered every call on the first try, so the retry wrapper never had to wait.
- An earlier run of the same code through the Gemini API free tier took 1375.6 seconds because five calls answered 503 and had to retry. The console output of that run is kept in `sample_run-apikey-version.log`.
- Observation on the sources: the three search agents generate plausible results with Gemini rather than calling real search APIs, and the fact checker flagged several arXiv IDs in the answer as likely fabricated. The bibliography shows the workflow's citation formatting, not sources to trust without checking.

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
tests/test_workflow.py      Rubric checks with a fake client
.env.example                Settings template
research_report.md          Report from the custom query run
sample_run.log              Console output of the lab run (Vertex AI)
sample_run-apikey-version.log  Console output of the earlier Gemini API free tier run
```
