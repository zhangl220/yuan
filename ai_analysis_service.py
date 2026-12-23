import json
import os
from typing import Any, Dict, List, Optional

from openai import OpenAI


class AIAnalysisService:
    """Unified health analysis service using OpenAI-compatible chat APIs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.3,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY") or os.getenv("AI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL") or os.getenv("AI_API_BASE_URL")
        self.model = model or os.getenv("OPENAI_MODEL") or os.getenv("AI_MODEL") or "gpt-4o-mini"
        self.temperature = temperature

        if not self.api_key:
            raise ValueError("Missing API key. Please set OPENAI_API_KEY or AI_API_KEY.")

        client_kwargs: Dict[str, Any] = {"api_key": self.api_key}
        if self.base_url:
            client_kwargs["base_url"] = self.base_url

        self.client = OpenAI(**client_kwargs)

    def analyze_daily_health(
        self,
        diet_records: List[Dict[str, Any]],
        exercise_records: List[Dict[str, Any]],
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        system_prompt = self._build_system_prompt()
        user_prompt = self._build_user_prompt(diet_records, exercise_records, user_profile)

        response = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        content = response.choices[0].message.content or "{}"
        result = self._parse_json_content(content)
        return self._normalize_result(result)

    def _build_system_prompt(self) -> str:
        return (
            "You are a professional fitness coach and nutritionist. "
            "Analyze the user's daily diet and exercise records, then return only JSON. "
            "Your analysis must be practical, concise, and safe. "
            "Do not output markdown, explanations, or any text outside JSON."
        )

    def _build_user_prompt(
        self,
        diet_records: List[Dict[str, Any]],
        exercise_records: List[Dict[str, Any]],
        user_profile: Optional[Dict[str, Any]] = None,
    ) -> str:
        output_schema = {
            "nutrition_evaluation": {
                "summary": "string",
                "calorie_assessment": "string",
                "macronutrient_assessment": "string",
                "highlights": ["string"],
                "risks": ["string"],
            },
            "tomorrow_diet_suggestions": ["string"],
            "training_recovery_suggestions": ["string"],
        }

        payload = {
            "user_profile": user_profile or {},
            "diet_records": diet_records,
            "exercise_records": exercise_records,
            "required_output_schema": output_schema,
        }

        return (
            "Please analyze the following health records for today.\n"
            "Focus on nutrition intake quality, what to adjust in tomorrow's meals, "
            "and how the user should recover from today's training.\n"
            "Return strictly valid JSON matching the required schema.\n\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

    def _parse_json_content(self, content: Any) -> Dict[str, Any]:
        if isinstance(content, list):
            content = "".join(
                item.get("text", "") if isinstance(item, dict) else str(item)
                for item in content
            )

        text = str(content).strip()
        if text.startswith("```json"):
            text = text[7:].strip()
        if text.startswith("```"):
            text = text[3:].strip()
        if text.endswith("```"):
            text = text[:-3].strip()

        return json.loads(text)

    def _normalize_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "nutrition_evaluation": result.get("nutrition_evaluation", {}),
            "tomorrow_diet_suggestions": result.get("tomorrow_diet_suggestions", []),
            "training_recovery_suggestions": result.get("training_recovery_suggestions", []),
        }
