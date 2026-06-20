"""
Provider-agnostic multimodal client. Returns a uniform dict:
    {"raw_json": dict, "input_tokens": int, "output_tokens": int}
raises LLMError on failure (caller retries with backoff).
"""
import io
import json
import re
from dataclasses import dataclass
from typing import List

from PIL import Image


class LLMError(Exception):
    pass


@dataclass
class LLMResult:
    raw_json: dict
    input_tokens: int
    output_tokens: int


def _extract_json(text: str) -> dict:
    """Models sometimes wrap JSON in ```json fences despite instructions; strip them."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        # last resort: grab the largest {...} blob
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        raise LLMError(f"Model did not return valid JSON: {e}\nRaw text: {text[:500]}")


class BaseLLMClient:
    def assess(self, system_prompt: str, user_prompt: str, images: List[dict]) -> LLMResult:
        raise NotImplementedError


class GeminiClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self._genai = genai
        self.model = genai.GenerativeModel(model, system_instruction=None)
        self.model_name = model

    def assess(self, system_prompt: str, user_prompt: str, images: List[dict]) -> LLMResult:
        parts = [system_prompt, user_prompt]
        for img in images:
            if img["image"] is not None:
                parts.append(f"Image ID: {img['id']}")
                parts.append(img["image"])

        response = self.model.generate_content(
            parts,
            generation_config={"response_mime_type": "application/json", "temperature": 0.1},
        )
        text = response.text
        usage = getattr(response, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", 0) if usage else 0
        out_tok = getattr(usage, "candidates_token_count", 0) if usage else 0
        return LLMResult(_extract_json(text), in_tok, out_tok)


class AnthropicClient(BaseLLMClient):
    def __init__(self, api_key: str, model: str):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def assess(self, system_prompt: str, user_prompt: str, images: List[dict]) -> LLMResult:
        content = [{"type": "text", "text": user_prompt}]
        for img in images:
            if img["image"] is None:
                continue
            buf = io.BytesIO()
            im = img["image"].convert("RGB")
            im.save(buf, format="JPEG")
            import base64
            b64 = base64.b64encode(buf.getvalue()).decode()
            content.insert(0, {"type": "text", "text": f"Image ID: {img['id']}"})
            content.insert(1, {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
            })

        resp = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": content}],
        )
        text = "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
        return LLMResult(
            _extract_json(text), resp.usage.input_tokens, resp.usage.output_tokens
        )


class MockClient(BaseLLMClient):
    """
    Deterministic, heuristic, offline-only stand-in. Used to smoke-test the
    surrounding pipeline (CSV I/O, schema coercion, caching, concurrency,
    eval scoring) WITHOUT spending real API calls or needing network access.
    It does keyword-matching on the conversation text, not real vision -- it
    is intentionally not good at the actual task. Never use for the real
    submission.
    """

    KEYWORD_PART = {
        "bumper": ("front_bumper", "dent"), "rear bumper": ("rear_bumper", "dent"),
        "door": ("door", "dent"), "windshield": ("windshield", "glass_shatter"),
        "mirror": ("side_mirror", "missing_part"), "headlight": ("headlight", "broken_part"),
        "screen": ("screen", "crack"), "keyboard": ("keyboard", "broken_part"),
        "hinge": ("hinge", "broken_part"), "box": ("box", "crushed_packaging"),
        "seal": ("seal", "torn_packaging"), "corner": ("package_corner", "crushed_packaging"),
    }

    def assess(self, system_prompt: str, user_prompt: str, images: List[dict]) -> LLMResult:
        text = user_prompt.lower()
        part, issue = "unknown", "unknown"
        for kw, (p, i) in self.KEYWORD_PART.items():
            if kw in text:
                part, issue = p, i
                break
        has_images = any(im["image"] is not None for im in images)
        ids = [im["id"] for im in images if im["image"] is not None]
        result = {
            "evidence_standard_met": has_images,
            "evidence_standard_met_reason": "Mock: images present" if has_images else "Mock: no readable images",
            "risk_flags": [] if has_images else ["damage_not_visible"],
            "issue_type": issue if has_images else "unknown",
            "object_part": part,
            "claim_status": "supported" if has_images and issue != "unknown" else "not_enough_information",
            "claim_status_justification": f"Mock heuristic match on keyword for part={part}.",
            "supporting_image_ids": ids,
            "severity": "medium" if has_images else "unknown",
        }
        fake_in_tok = len(user_prompt.split()) + 250 * len(ids)
        fake_out_tok = 120
        return LLMResult(result, fake_in_tok, fake_out_tok)


def get_client(provider: str, **kwargs) -> BaseLLMClient:
    if provider == "gemini":
        return GeminiClient(kwargs["api_key"], kwargs["model"])
    if provider == "anthropic":
        return AnthropicClient(kwargs["api_key"], kwargs["model"])
    if provider == "mock":
        return MockClient()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider}")
