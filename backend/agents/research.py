from __future__ import annotations

from pydantic import BaseModel

from backend.llm.client import LLMClient, LLMClientError
from backend.tools.search_docs import search_faiss


class ResearchOutput(BaseModel):
    summary: str
    sources: list[str]
    chunks_used: int
    has_code_examples: bool


class ResearchAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    @staticmethod
    def build_queries(topic: str, subtopics: list[str]) -> list[str]:
        queries = [topic]
        queries.extend(subtopics)
        return queries[:4]

    async def research(self, topic: str, subtopics: list[str]) -> ResearchOutput:
        queries = self.build_queries(topic=topic, subtopics=subtopics)
        all_chunks: list[dict] = []

        for query in queries:
            all_chunks.extend(search_faiss(query=query, top_k=5))

        unique_sources = sorted(
            {
                str(chunk.get("metadata", {}).get("url", "")).strip()
                for chunk in all_chunks
                if chunk.get("metadata", {}).get("url")
            }
        )

        combined_text = "\n\n".join(
            str(chunk.get("text", "")).strip() for chunk in all_chunks if chunk.get("text")
        )

        if not combined_text:
            return ResearchOutput(
                summary=f"Limited information found on {topic}.",
                sources=unique_sources,
                chunks_used=0,
                has_code_examples=False,
            )

        synthesis_prompt = (
            "You are a research assistant for an educational AI system. "
            "You have retrieved relevant text chunks from a CS education knowledge base. "
            "Synthesize key facts relevant to the question. "
            "Rules: be factual, do not add info not in chunks, keep under 200 words.\n\n"
            f"Topic: {topic}\n"
            f"Subtopics: {', '.join(subtopics)}\n\n"
            "Retrieved content:\n---\n"
            f"{combined_text}\n"
            "---\n"
            "Provide a concise synthesis of key concepts with technical details if present."
        )

        try:
            response = await self.llm_client.generate(synthesis_prompt, temperature=0.3, max_tokens=500)
            summary = response.text
        except LLMClientError:
            summary = f"Limited information found on {topic}."

        has_code_examples = "```" in combined_text or "def " in combined_text or "function " in combined_text

        return ResearchOutput(
            summary=summary,
            sources=unique_sources,
            chunks_used=len(all_chunks),
            has_code_examples=has_code_examples,
        )
