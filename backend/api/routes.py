from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.agents.planner import PlannerAgent
from backend.agents.research import ResearchAgent
from backend.api.schemas import ChatRequest, ChatResponse, HealthResponse
from backend.config import settings
from backend.llm.client import LLMClient, LLMClientError

router = APIRouter()
llm_client = LLMClient()
planner_agent = PlannerAgent(llm_client=llm_client)
research_agent = ResearchAgent(llm_client=llm_client)


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        service=settings.app_name,
        environment=settings.app_env,
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    plan = await planner_agent.plan(payload.message)
    research = await research_agent.research(topic=plan.topic, subtopics=plan.subtopics)

    try:
        prompt = (
            "You are EduMind, a CS and programming education assistant. "
            f"Mode: {plan.mode}. "
            "Provide a concise and practical answer. Use the research summary when available.\n\n"
            f"Research summary: {research.summary}\n\n"
            f"User message: {payload.message}"
        )
        llm_result = await llm_client.generate(prompt)
    except LLMClientError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return ChatResponse(
        answer=llm_result.text,
        mode=plan.mode,
        topic=plan.topic,
        subtopics=plan.subtopics,
        difficulty=plan.difficulty,
        provider=llm_result.provider,
        model=llm_result.model,
    )
