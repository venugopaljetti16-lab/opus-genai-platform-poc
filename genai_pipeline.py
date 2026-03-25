"""
GenAI Application Pipeline
Demonstrates: prompt chain orchestration, context management,
response validation, and safety checks — Opus AI Engineer POC.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class PipelineStepType(Enum):
    RETRIEVAL = "retrieval"         # RAG context retrieval
    PROMPT_TEMPLATE = "prompt_template"  # inject context into prompt
    GENERATION = "generation"       # LLM call
    VALIDATION = "validation"       # check output quality/safety
    TRANSFORM = "transform"         # post-process output


class SafetyCategory(Enum):
    SAFE = "safe"
    PII_DETECTED = "pii_detected"
    HARMFUL_CONTENT = "harmful_content"
    OFF_TOPIC = "off_topic"


class GenerationStatus(Enum):
    SUCCESS = "success"
    FAILED_SAFETY = "failed_safety"
    FAILED_VALIDATION = "failed_validation"
    FAILED_RETRIEVAL = "failed_retrieval"
    ERROR = "error"


@dataclass
class RetrievedDocument:
    doc_id: str
    content: str
    relevance_score: float      # 0.0–1.0
    source: str


@dataclass
class PromptContext:
    """Context assembled for a generation step."""
    user_query: str
    retrieved_docs: list[RetrievedDocument] = field(default_factory=list)
    system_prompt: str = ""
    max_tokens: int = 512
    temperature: float = 0.3

    @property
    def context_text(self) -> str:
        if not self.retrieved_docs:
            return ""
        return "\n".join(f"[{d.source}] {d.content}" for d in self.retrieved_docs)


@dataclass
class GenerationResult:
    """Result of a GenAI pipeline execution."""
    pipeline_id: str
    query: str
    status: GenerationStatus
    response: Optional[str]
    safety_category: SafetyCategory
    validation_score: float             # 0.0–1.0 confidence
    tokens_used: int
    retrieved_doc_count: int
    step_log: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "pipeline_id": self.pipeline_id,
            "status": self.status.value,
            "safety_category": self.safety_category.value,
            "validation_score": round(self.validation_score, 3),
            "tokens_used": self.tokens_used,
            "retrieved_doc_count": self.retrieved_doc_count,
            "response_length": len(self.response) if self.response else 0,
            "step_count": len(self.step_log),
        }


class MockDocumentIndex:
    """In-memory document store for testing RAG retrieval."""

    def __init__(self):
        self._docs: list[RetrievedDocument] = []

    def add(self, doc: RetrievedDocument) -> None:
        self._docs.append(doc)

    def search(self, query: str, top_k: int = 3, min_score: float = 0.5) -> list[RetrievedDocument]:
        """Simple keyword-based mock retrieval."""
        query_words = set(query.lower().split())
        scored = []
        for doc in self._docs:
            doc_words = set(doc.content.lower().split())
            overlap = len(query_words & doc_words)
            if overlap > 0:
                score = min(1.0, overlap / max(len(query_words), 1) * doc.relevance_score)
                scored.append((score, doc))
        scored.sort(key=lambda x: -x[0])
        return [d for s, d in scored[:top_k] if s >= min_score]


class GenAIPipeline:
    """
    Orchestrates a GenAI application pipeline:
    - RAG retrieval from document index
    - Prompt template assembly with context injection
    - Mock LLM generation (deterministic for testing)
    - Safety classification (PII, harmful content, off-topic detection)
    - Response validation (length, coherence score)
    - Step-by-step audit log
    """

    MIN_RETRIEVAL_SCORE = 0.3
    MIN_VALIDATION_SCORE = 0.5
    PII_PATTERNS = ["@", "ssn:", "dob:", "passport:"]
    HARMFUL_PATTERNS = ["harm", "illegal", "weapon", "exploit"]
    MAX_RESPONSE_TOKENS = 1024

    def __init__(self, document_index: MockDocumentIndex):
        self.index = document_index
        self._call_log: list[GenerationResult] = []

    def _safety_check(self, text: str) -> SafetyCategory:
        lower = text.lower()
        for p in self.PII_PATTERNS:
            if p in lower:
                return SafetyCategory.PII_DETECTED
        for p in self.HARMFUL_PATTERNS:
            if p in lower:
                return SafetyCategory.HARMFUL_CONTENT
        return SafetyCategory.SAFE

    def _mock_generate(self, context: PromptContext) -> tuple[str, int]:
        """Deterministic mock generation based on context."""
        if context.retrieved_docs:
            top_doc = context.retrieved_docs[0]
            response = f"Based on available context: {top_doc.content[:100]}... [answer generated]"
        else:
            response = f"No relevant context found. General response to: {context.user_query[:50]}"
        tokens = len(response.split())
        return response, tokens

    def _validate_response(self, response: str, context: PromptContext) -> float:
        """Score response quality 0–1."""
        if not response or len(response) < 10:
            return 0.0
        # Penalise very short responses or those that don't address the query
        query_words = set(context.user_query.lower().split())
        response_words = set(response.lower().split())
        overlap = len(query_words & response_words)
        base_score = min(1.0, overlap / max(len(query_words), 1))
        length_bonus = min(0.3, len(response) / 500)
        return min(1.0, base_score + length_bonus)

    def run(self, pipeline_id: str, query: str, max_tokens: int = 512) -> GenerationResult:
        """Execute the full GenAI pipeline for a user query."""
        step_log: list[dict] = []

        # Step 1: Safety check on input
        input_safety = self._safety_check(query)
        step_log.append({"step": "input_safety", "result": input_safety.value})
        if input_safety != SafetyCategory.SAFE:
            result = GenerationResult(
                pipeline_id=pipeline_id, query=query,
                status=GenerationStatus.FAILED_SAFETY,
                response=None,
                safety_category=input_safety,
                validation_score=0.0,
                tokens_used=0,
                retrieved_doc_count=0,
                step_log=step_log,
            )
            self._call_log.append(result)
            return result

        # Step 2: RAG retrieval
        docs = self.index.search(query, top_k=3, min_score=self.MIN_RETRIEVAL_SCORE)
        step_log.append({"step": "retrieval", "docs_found": len(docs)})

        # Step 3: Build context
        context = PromptContext(
            user_query=query,
            retrieved_docs=docs,
            system_prompt="You are a helpful AI assistant.",
            max_tokens=max_tokens,
        )
        step_log.append({"step": "context_assembly", "context_docs": len(docs)})

        # Step 4: Generation
        response, tokens = self._mock_generate(context)
        step_log.append({"step": "generation", "tokens": tokens})

        # Step 5: Safety check on output
        output_safety = self._safety_check(response)
        step_log.append({"step": "output_safety", "result": output_safety.value})
        if output_safety != SafetyCategory.SAFE:
            result = GenerationResult(
                pipeline_id=pipeline_id, query=query,
                status=GenerationStatus.FAILED_SAFETY,
                response=None,
                safety_category=output_safety,
                validation_score=0.0,
                tokens_used=tokens,
                retrieved_doc_count=len(docs),
                step_log=step_log,
            )
            self._call_log.append(result)
            return result

        # Step 6: Validation
        score = self._validate_response(response, context)
        step_log.append({"step": "validation", "score": score})
        if score < self.MIN_VALIDATION_SCORE:
            result = GenerationResult(
                pipeline_id=pipeline_id, query=query,
                status=GenerationStatus.FAILED_VALIDATION,
                response=response,
                safety_category=SafetyCategory.SAFE,
                validation_score=score,
                tokens_used=tokens,
                retrieved_doc_count=len(docs),
                step_log=step_log,
            )
            self._call_log.append(result)
            return result

        result = GenerationResult(
            pipeline_id=pipeline_id, query=query,
            status=GenerationStatus.SUCCESS,
            response=response,
            safety_category=SafetyCategory.SAFE,
            validation_score=score,
            tokens_used=tokens,
            retrieved_doc_count=len(docs),
            step_log=step_log,
        )
        self._call_log.append(result)
        return result

    def get_call_log(self) -> list[GenerationResult]:
        return list(self._call_log)
