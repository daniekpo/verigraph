"""Gemini chat client wrapper."""

from __future__ import annotations

import os
import logging
from typing import Any

import dotenv
from PIL import Image
from typing_extensions import override

from verigraph.utils.chat_client import ChatClient

dotenv.load_dotenv(".env", override=True)

LOGGER = logging.getLogger(__name__)


class GeminiChatClient(ChatClient):
    """Gemini-backed multimodal chat client."""

    DEFAULT_MODEL = "gemini-1.5-pro-preview-0409"

    def __init__(
        self,
        model_name: str | None = None,
        result_parser=None,
    ) -> None:
        self.chat_history_buffer: str = ""
        self.messages: list[dict[str, Any]] = []
        self.prev_response: str | None = None
        self.result_parser = result_parser

        import google.generativeai as genai

        genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
        model_name = self._resolve_model_name(model_name)
        self.client = genai.GenerativeModel(model_name)

    @classmethod
    def _resolve_model_name(cls, model_name: str | None) -> str:
        """Use the Gemini default when an OpenAI model name is left in config."""
        if model_name is None or model_name.startswith("gpt-"):
            if model_name is not None:
                LOGGER.warning(
                    "Ignoring OpenAI model name %r for Gemini; using %s. "
                    "Set models.llm_model or sgg.model to a Gemini model to override.",
                    model_name,
                    cls.DEFAULT_MODEL,
                )
            return cls.DEFAULT_MODEL

        return model_name

    @override
    def begin_chat(
        self,
        prompt: str,
        images: list[str] | None = None,
        save_path: str | None = None,
    ) -> Any:
        self.messages.clear()

        message = self._create_msg_content(prompt, images)
        self.chat_history_buffer += f"## User\n{prompt}\n\n"

        self.messages.append(message)
        return self._send_message(save_path=save_path)

    @override
    def continue_chat(
        self,
        prompt: str,
        images: list[str] | None = None,
        save_path: str | None = None,
    ) -> Any:
        message = self._create_msg_content(prompt, images)
        self.chat_history_buffer += f"## User\n{prompt}\n\n"

        self.messages.extend(
            [
                {"role": "model", "parts": [self.prev_response]},
                message,
            ]
        )
        return self._send_message(save_path=save_path)

    @override
    def save_chat(self, filepath: str) -> None:
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(filepath, "w") as file_obj:
            file_obj.write(self.chat_history_buffer)

    def _create_msg_content(
        self, prompt: str, image_paths: list[str] | None = None
    ) -> dict[str, Any]:
        parts: list[Any] = [prompt]
        for img_path in image_paths or []:
            parts.append(Image.open(img_path))

        return {"role": "user", "parts": parts}

    def _send_message(self, save_path: str | None = None) -> Any:
        response = self.client.generate_content(self.messages)
        response_text = response.text
        self.prev_response = response_text
        self.chat_history_buffer += f"## Agent\n{response_text}\n\n"

        if save_path is not None:
            directory = os.path.dirname(save_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(save_path, "w") as file_obj:
                file_obj.write(self.chat_history_buffer)

        if self.result_parser is not None:
            return self.result_parser(response_text)

        return response_text
