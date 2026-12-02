"""AWS Bedrock LLM provider registered with Semantica."""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Type

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import BaseModel, ValidationError
from semantica.semantic_extract.providers import BaseProvider
from semantica.semantic_extract.registry import provider_registry
from semantica.utils.exceptions import ProcessingError

from .config import get_settings


class BedrockProvider(BaseProvider):
    """Semantica-compatible LLM provider backed by AWS Bedrock Runtime."""

    def __init__(self, model: str | None = None, **kwargs: Any):
        settings = get_settings()
        self.model = model or settings.bedrock_model_id
        self.region = kwargs.get("region") or settings.region
        self.max_tokens = int(kwargs.get("max_tokens") or settings.bedrock_max_tokens)
        self.temperature = float(
            kwargs.get("temperature")
            if kwargs.get("temperature") is not None
            else settings.bedrock_temperature
        )
        self.max_retries = int(kwargs.get("max_retries") or settings.llm_max_retries)

        api_key = kwargs.get("api_key") or settings.bedrock_api_key
        if api_key and not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
            os.environ["AWS_BEARER_TOKEN_BEDROCK"] = api_key

        self.client = boto3.client(
            "bedrock-runtime",
            region_name=self.region,
            config=Config(read_timeout=180, connect_timeout=30, retries={"max_attempts": 2}),
        )

    def is_available(self) -> bool:
        return bool(
            os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
            or os.environ.get("AWS_ACCESS_KEY_ID")
            or os.environ.get("AWS_PROFILE")
        )

    def generate(self, prompt: str, **kwargs: Any) -> str:
        max_tokens = int(kwargs.get("max_tokens") or self.max_tokens)
        temperature = float(
            kwargs.get("temperature")
            if kwargs.get("temperature") is not None
            else self.temperature
        )
        retries = max(1, int(kwargs.get("max_retries") or self.max_retries))
        last_error: Exception | None = None

        system_prompt = kwargs.get("system_prompt")
        for attempt in range(retries):
            try:
                converse_kwargs: dict[str, Any] = {
                    "modelId": self.model,
                    "messages": [{"role": "user", "content": [{"text": prompt}]}],
                    "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
                }
                if system_prompt:
                    converse_kwargs["system"] = [{"text": str(system_prompt)}]
                response = self.client.converse(**converse_kwargs)
                blocks = response.get("output", {}).get("message", {}).get("content", [])
                return "".join(b.get("text", "") for b in blocks if isinstance(b, dict)).strip()
            except (BotoCoreError, ClientError, Exception) as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(min(16, 2**attempt))
        raise ProcessingError(f"Bedrock generation failed: {last_error}")

    def generate_structured(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        raw = self.generate(prompt, **kwargs)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not match:
                raise ProcessingError(f"Bedrock did not return valid JSON: {raw[:200]}")
            parsed = json.loads(match.group(0))
        if not isinstance(parsed, dict):
            raise ProcessingError("Expected JSON object from Bedrock")
        return parsed

    def generate_typed(
        self,
        prompt: str,
        schema: Type[BaseModel],
        max_retries: int = 3,
        **kwargs: Any,
    ) -> BaseModel:
        retries = max(1, int(max_retries or self.max_retries))
        last_error: Exception | None = None
        requested = int(kwargs.get("max_tokens") or self.max_tokens)
        call_kwargs = {k: v for k, v in kwargs.items() if k != "max_tokens"}

        for attempt in range(retries):
            try:
                # No artificial 8192 ceiling — use the requested budget as-is.
                parsed = self.generate_structured(
                    prompt, max_retries=1, max_tokens=requested, **call_kwargs
                )
                return schema.model_validate(parsed)
            except (ProcessingError, ValidationError, Exception) as exc:
                last_error = exc
                if attempt + 1 < retries:
                    time.sleep(min(8, 2**attempt))
        raise ProcessingError(f"Failed to generate typed output after {retries} attempts: {last_error}")


def register_bedrock_provider() -> None:
    """Register the Bedrock provider with Semantica's global provider registry."""
    provider_registry.register("bedrock", BedrockProvider)
