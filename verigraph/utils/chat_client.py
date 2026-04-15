"""Chat client abstractions for supported LLM providers."""

from __future__ import annotations

import base64
import os
from abc import ABC, abstractmethod
from io import BytesIO
from typing import Any

import dotenv
from openai import OpenAI
from PIL import Image
from typing_extensions import override

dotenv.load_dotenv(".env", override=True)


class ChatClient(ABC):
    """Shared multimodal chat client interface used by evaluation scripts."""

    @abstractmethod
    def begin_chat(
        self,
        prompt: str,
        images: list[str] | None = None,
        save_path: str | None = None,
    ) -> Any:
        """Start a new chat interaction."""
        raise NotImplementedError

    @abstractmethod
    def continue_chat(
        self,
        prompt: str,
        images: list[str] | None = None,
        save_path: str | None = None,
    ) -> Any:
        """Continue an existing chat interaction."""
        raise NotImplementedError

    @abstractmethod
    def save_chat(self, filepath: str) -> None:
        """Persist the current chat transcript."""
        raise NotImplementedError


class OpenAIChatClient(ChatClient):
    """OpenAI-backed multimodal chat client."""

    def __init__(self, model_name: str, api_key: str | None, result_parser=None):
        self.chat_history_buffer: str = ""
        self.model_name: str = model_name
        self.client: OpenAI = OpenAI(api_key=api_key)
        self.messages: list[dict[str, Any]] = []
        self.prev_response: str | None = None
        self.result_parser = result_parser
        self.seed: int = 0

    def encode_image(self, img: str | Any) -> str:
        """Encode an image path or array-like image as base64."""
        if isinstance(img, str):
            with open(img, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")

        image = Image.fromarray(img)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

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
        return self._send_message(save_path)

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
                {"role": "assistant", "content": self.prev_response},
                message,
            ]
        )
        return self._send_message(save_path)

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
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

        for image_path in image_paths or []:
            if image_path is None:
                continue

            base64_image = self.encode_image(image_path)
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                }
            )

        return {"role": "user", "content": content}

    def _send_message(self, save_path: str | None = None) -> Any:
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=self.messages,
            temperature=0,
            max_tokens=1024,
            top_p=1.0,
            frequency_penalty=0,
            presence_penalty=0,
            seed=self.seed,
        )

        message = response.choices[0].message.content
        if message is None:
            raise RuntimeError("OpenAI response did not include message content.")

        self.prev_response = message
        self.chat_history_buffer += f"## Agent\n{message}\n\n"

        if save_path:
            directory = os.path.dirname(save_path)
            if directory:
                os.makedirs(directory, exist_ok=True)
            with open(save_path, "w") as file_obj:
                file_obj.write(self.chat_history_buffer)

        if self.result_parser is not None:
            return self.result_parser(message)

        return message
