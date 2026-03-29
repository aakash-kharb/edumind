from __future__ import annotations

import json
import re
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from backend.config import settings
from backend.llm.client import LLMClient, LLMClientError


class PlannerOutput(BaseModel):
    mode: Literal["qa", "study_plan", "quiz"]
    topic: str
    subtopics: list[str] = Field(min_length=2, max_length=4)
    difficulty: Literal["beginner", "intermediate", "advanced"]
    agents_needed: list[str]
    duration_weeks: int | None
    num_questions: int | None = 5


class PlannerAgent:
    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or LLMClient()

    async def plan(self, user_query: str) -> PlannerOutput:
        system_prompt = (
            "You are a planning agent for EduMind, an AI system that helps people learn CS and programming. "
            "Analyze the user's query and return a structured plan. "
            "Modes available: qa, study_plan, quiz. "
            "Rules: Return only valid JSON. If mode is unclear, default to qa. "
            "Subtopics must be 2-4 specific aspects."
        )

        user_prompt = (
            f"Query: {user_query}\n\n"
            "Return this exact JSON structure:\n"
            "{\n"
            '  "mode": "qa | study_plan | quiz",\n'
            '  "topic": "main topic as a short phrase",\n'
            '  "subtopics": ["subtopic 1", "subtopic 2"],\n'
            '  "difficulty": "beginner | intermediate | advanced",\n'
            '  "agents_needed": ["research"],\n'
            '  "duration_weeks": null,\n'
            '  "num_questions": null\n'
            "}\n\n"
            "Notes:\n"
            "- duration_weeks: fill only for study_plan mode, else null\n"
            "- num_questions: fill only for quiz mode (default 5), else null\n"
            "- agents_needed: always include research, add curriculum for study_plan, quiz for quiz"
        )

        combined_prompt = f"System:\n{system_prompt}\n\nUser:\n{user_prompt}"

        try:
            response = await self.llm_client.generate(
                combined_prompt,
                temperature=0.1,
                max_tokens=min(settings.llm_max_tokens, 300),
            )
            return self._parse_output(response.text)
        except (LLMClientError, ValidationError, json.JSONDecodeError):
            # Single retry with stricter instruction when first parse fails.
            retry_prompt = (
                f"{combined_prompt}\n\n"
                "IMPORTANT RETRY: Return ONLY strict JSON. No markdown, no explanations, no code fences."
            )
            try:
                response = await self.llm_client.generate(
                    retry_prompt,
                    temperature=0.1,
                    max_tokens=min(settings.llm_max_tokens, 300),
                )
                return self._parse_output(response.text)
            except (LLMClientError, ValidationError, json.JSONDecodeError):
                return infer_mode_and_topic_fallback(user_query)

    @staticmethod
    def _parse_output(text: str) -> PlannerOutput:
        cleaned_text = text.strip()
        if cleaned_text.startswith("```"):
            cleaned_text = cleaned_text.strip("`")
            cleaned_text = cleaned_text.replace("json", "", 1).strip()

        match = re.search(r"\{.*\}", cleaned_text, flags=re.DOTALL)
        json_text = match.group(0) if match else cleaned_text
        return PlannerOutput.model_validate_json(json_text)


def infer_mode_and_topic_fallback(message: str) -> PlannerOutput:
    lowered_message = message.lower()
    topic = message.strip()

    if "quiz" in lowered_message or "mcq" in lowered_message:
        return PlannerOutput(
            mode="quiz",
            topic=topic,
            subtopics=["core definitions", "practical questions"],
            difficulty="intermediate",
            agents_needed=["research", "quiz"],
            duration_weeks=None,
            num_questions=5,
        )

    if "study plan" in lowered_message or "roadmap" in lowered_message:
        return PlannerOutput(
            mode="study_plan",
            topic=topic,
            subtopics=["fundamentals", "practice roadmap"],
            difficulty="beginner",
            agents_needed=["research", "curriculum"],
            duration_weeks=2,
            num_questions=None,
        )

    if "learn" in lowered_message and "how" not in lowered_message:
        return PlannerOutput(
            mode="study_plan",
            topic=topic,
            subtopics=["foundations", "guided practice"],
            difficulty="beginner",
            agents_needed=["research", "curriculum"],
            duration_weeks=2,
            num_questions=None,
        )

    return PlannerOutput(
        mode="qa",
        topic=topic,
        subtopics=["concept overview", "examples"],
        difficulty="beginner",
        agents_needed=["research"],
        duration_weeks=None,
        num_questions=None,
    )
