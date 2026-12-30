import json
import os
from typing import Any, Dict

from google import genai
from google.adk.agents import LlmAgent
from google.genai.types import GenerateContentConfig


class DomainClassifierAgent(LlmAgent):
    """
    Classifies research queries into appropriate domains.

    This agent analyzes queries and routes them to appropriate specialist
    processing based on domain, complexity, and content type.

    """

    def __init__(self, model: str = "gemini-3.8-flash"):
        """Initialize the domain classifier agent.

        Args:
            model: Gemini model name
        """
        instruction = """You are a research query classification specialist.

Your role:
1. Analyze research queries to determine their primary domain
2. Assess query complexity and depth
3. Provide confidence scores for routing decisions
4. Suggest fallback options for ambiguous queries

Supported domains:
- computer_science: AI, ML, software engineering, algorithms, systems
- biology: Life sciences, genetics, ecology, medicine, neuroscience
- physics: Theoretical physics, quantum mechanics, astrophysics, materials
- chemistry: Organic, inorganic, physical chemistry, biochemistry
- medicine: Clinical research, diagnostics, treatments, public health
- economics: Finance, markets, policy, behavioral economics
- psychology: Cognitive, social, clinical, developmental psychology
- mathematics: Pure math, applied math, statistics, optimization
- engineering: Mechanical, electrical, civil, aerospace engineering
- interdisciplinary: Crosses multiple domains

Query complexity levels:
- low: Simple definition or concept explanation
- moderate: Requires synthesis of multiple sources
- high: Deep analysis, cutting-edge research, or complex synthesis

Output format (JSON):
{
  "domain": "primary_domain",
  "confidence": 0.0-1.0,
  "complexity": "low/moderate/high",
  "reasoning": "Why this domain was selected",
  "alternative_domains": ["backup1", "backup2"],
  "recommended_sources": ["web", "arxiv", "scholar"],
  "specialist_agent": "domain_name_specialist"
}

Confidence guidelines:
- >0.9: Very clear domain match
- 0.7-0.9: Strong match with minor ambiguity
- 0.5-0.7: Moderate match, consider alternatives
- <0.5: Unclear, use general/interdisciplinary

Be precise in classification but acknowledge uncertainty when present."""

        # Low temperature and a JSON response type keep routing decisions stable,
        # so the same query gets the same domain on repeated runs.
        super().__init__(
            name="domain_classifier",
            model=model,
            instruction=instruction,
            generate_content_config=GenerateContentConfig(
                temperature=0.3,
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
        )

    def classify(self, client: genai.Client, query: str) -> Dict[str, Any]:
        """Classify a research query using a direct genai.Client call.

        The agent's own instruction and generation config drive the call.

        Args:
            client: Configured genai.Client
            query: Research question

        Returns:
            Classification results with domain, confidence and complexity
        """
        prompt = f"{self.instruction}\n\nuser: Classify this research query: {query}"

        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=self.generate_content_config
        )

        try:
            result = json.loads(response.text)
        except json.JSONDecodeError:
            result = {
                'domain': 'interdisciplinary',
                'confidence': 0.5,
                'complexity': 'moderate',
                'reasoning': 'Classification failed - JSON parse error',
                'alternative_domains': [],
                'recommended_sources': ['web', 'arxiv', 'scholar'],
                'specialist_agent': 'interdisciplinary_specialist',
                '_metadata': {'agent': self.name, 'error': 'json_parse_error'}
            }

        result.setdefault('specialist_agent', f"{result.get('domain', 'general')}_specialist")
        result['_metadata'] = {
            'agent': self.name,
            'model': self.model,
            'execution': 'direct_genai_client'
        }
        return result


class QueryComplexityAgent(LlmAgent):
    """
    Assesses query complexity for resource allocation.

    """

    def __init__(self, model: str = "gemini-3.8-flash"):
        """Initialize the complexity assessment agent.

        Args:
            model: Gemini model name
        """
        instruction = """You are a query complexity assessment specialist.

Your role:
1. Analyze the depth and breadth of research queries
2. Estimate the resources needed to answer thoroughly
3. Recommend processing strategies based on complexity

Complexity factors:
- Scope: Narrow topic vs. broad synthesis
- Depth: Surface-level vs. cutting-edge research
- Interdisciplinarity: Single field vs. multiple domains
- Recency: Historical vs. latest developments
- Specificity: General overview vs. specific techniques

Output format (JSON):
{
  "complexity_score": 0.0-1.0,
  "complexity_level": "low/moderate/high",
  "factors": {
    "scope": "narrow/moderate/broad",
    "depth": "surface/moderate/deep",
    "interdisciplinary": true/false,
    "recency_required": true/false,
    "specificity": "general/moderate/specific"
  },
  "recommended_strategy": "Strategy description",
  "estimated_sources_needed": 10,
  "suggested_iterations": 2
}

Use this to help allocate appropriate resources for each query."""

        super().__init__(
            name="complexity_assessor",
            model=model,
            instruction=instruction,
            generate_content_config=GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=8192,
                response_mime_type="application/json"
            )
        )


def route_query(client: genai.Client, query: str, model: str = "gemini-3.8-flash") -> Dict[str, Any]:
    """Route a query to the specialist agent that should handle it.

    Args:
        client: Configured genai.Client
        query: Research question
        model: Gemini model name

    Returns:
        The classification plus the chosen route
    """
    classifier = DomainClassifierAgent(model=model)
    classification = classifier.classify(client, query)

    domain = classification.get('domain', 'interdisciplinary')
    classification['route'] = {
        'agent': classification.get('specialist_agent', f"{domain}_specialist"),
        'sources': classification.get('recommended_sources', ['web', 'arxiv', 'scholar'])
    }
    return classification


if __name__ == "__main__":
    # Determinism check: the same query should land in the same domain each time.
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    query = "How do forward deployed engineers secure AI agents in production environments?"

    for run in range(1, 4):
        result = route_query(client, query)
        print(f"Run {run}: Domain: {result['domain']} | Confidence: {result['confidence']:.2f} "
              f"| Routed to: {result['route']['agent']}")
