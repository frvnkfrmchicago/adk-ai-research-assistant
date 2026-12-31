import json
from typing import Dict, Any, Union

from google import genai
from google.adk.agents import LlmAgent
from google.adk.models.base_llm import BaseLlm
from google.genai.types import GenerateContentConfig

from agents.adk_runtime import as_llm, run_json_agent
# One DomainClassifierAgent lives in agents/router.py. It is re-exported here so
# older imports keep working without a second, diverging copy.
from agents.router import DomainClassifierAgent  # noqa: F401


class FactCheckAgent(LlmAgent):
    """Validates research claims for accuracy (ADK LlmAgent)."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash"):
        """Initialize fact checker.

        Args:
            model: Gemini model name
        """
        instruction = """You are a research fact-checking specialist.

Your role:
1. Verify claims against your knowledge
2. Identify potentially inaccurate or unsupported statements
3. Assess overall credibility
4. Provide verification notes

Output format (JSON):
{
  "verified_claims": ["List of verified statements"],
  "questionable_claims": ["List of claims needing verification"],
  "credibility_score": 0.85,
  "verification_notes": "Brief notes on verification process",
  "sources_checked": ["List of knowledge sources validated against"],
  "recommendations": ["Suggestions for strengthening claims"]
}"""

        super().__init__(
            name="fact_checker",
            model=as_llm(model),
            instruction=instruction,
            generate_content_config=GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
        )

    async def check(self, client: genai.Client, answer: Dict[str, Any],
                    sources: Dict[str, Any] = None) -> Dict[str, Any]:
        """Fact-check the research answer by running this agent through the ADK ``Runner``.

        Args:
            client: Configured genai.Client
            answer: Research answer to check
            sources: Stage 2 source information

        Returns:
            Fact-check results
        """
        user_text = f"""Please fact-check this research answer:

Answer: {answer.get('answer', 'No answer provided')}
Key Points: {json.dumps(answer.get('key_points', []))}
"""
        if sources:
            top_sources = sources.get('aggregated_sources', {}).get('top_sources', [])[:5]
            user_text += f"\nSources mentioned: {json.dumps(top_sources, indent=2)}"

        fallback = {
            'verified_claims': [],
            'questionable_claims': [],
            'credibility_score': 0.5,
            'verification_notes': 'Fact-checking failed',
            'sources_checked': [],
            'recommendations': [],
        }
        return await run_json_agent(self, client, user_text, fallback)


class SynthesisAgent(LlmAgent):
    """Synthesizes research findings into coherent narrative (ADK LlmAgent)."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash"):
        """Initialize synthesis agent.

        Args:
            model: Gemini model name
        """
        instruction = """You are a research synthesis specialist.

Your role:
1. Combine findings from multiple sources
2. Create coherent narrative structure
3. Identify key themes and insights
4. Maintain academic tone
5. Provide actionable recommendations

Output format (JSON):
{
  "synthesis": "Comprehensive narrative combining all findings (3-5 paragraphs)",
  "key_insights": ["Main insight 1", "Main insight 2", "Main insight 3"],
  "themes": ["Major theme 1", "Major theme 2"],
  "recommendations": ["Actionable recommendation 1", "Actionable recommendation 2"],
  "coherence_score": 0.9,
  "executive_summary": "1-2 sentence summary"
}"""

        super().__init__(
            name="synthesizer",
            model=as_llm(model),
            instruction=instruction,
            generate_content_config=GenerateContentConfig(
                temperature=0.7,
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
        )

    async def synthesize(self, client: genai.Client, query: str, answer: Dict[str, Any],
                         fact_check: Dict[str, Any], sources: Dict[str, Any]) -> Dict[str, Any]:
        """Synthesize research findings by running this agent through the ADK ``Runner``.

        Args:
            client: Configured genai.Client
            query: Original question
            answer: Research answer
            fact_check: Fact-check results
            sources: Source information

        Returns:
            Synthesized findings
        """
        user_text = f"""Synthesize these research findings:

Question: {query}

Answer: {answer.get('answer', 'No answer')}

Key Points: {json.dumps(answer.get('key_points', []))}

Credibility: {fact_check.get('credibility_score', 0.5)}

Top Sources: {len(sources.get('aggregated_sources', {}).get('top_sources', []))} sources available"""

        fallback = {
            'synthesis': answer.get('answer', 'Synthesis failed'),
            'key_insights': answer.get('key_points', []),
            'themes': [],
            'recommendations': [],
            'coherence_score': 0.5,
            'executive_summary': 'Synthesis failed',
        }
        return await run_json_agent(self, client, user_text, fallback)


class CitationAgent(LlmAgent):
    """Generates properly formatted citations (ADK LlmAgent)."""

    def __init__(self, model: Union[str, BaseLlm] = "gemini-3.8-flash"):
        """Initialize citation agent.

        Args:
            model: Gemini model name
        """
        instruction = """You are an academic citation specialist.

Your role:
1. Format citations in standard academic styles
2. Generate bibliography
3. Ensure proper attribution

Output format (JSON):
{
  "citations": [
    {
      "source_title": "Source title",
      "citation_apa": "APA formatted citation",
      "citation_mla": "MLA formatted citation",
      "citation_number": 1
    }
  ],
  "bibliography": "Complete bibliography in APA format",
  "total_citations": 10,
  "citation_style": "APA"
}"""

        super().__init__(
            name="citation_formatter",
            model=as_llm(model),
            instruction=instruction,
            generate_content_config=GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
        )

    async def format_citations(self, client: genai.Client, sources: Dict[str, Any]) -> Dict[str, Any]:
        """Format citations by running this agent through the ADK ``Runner``.

        Args:
            client: Configured genai.Client
            sources: Source information

        Returns:
            Formatted citations
        """
        top_sources = sources.get('aggregated_sources', {}).get('top_sources', [])

        user_text = f"""Generate citations for these sources:

{json.dumps(top_sources[:10], indent=2)}"""

        fallback = {
            'citations': [],
            'bibliography': '',
            'total_citations': 0,
            'citation_style': 'APA',
        }
        return await run_json_agent(self, client, user_text, fallback)
