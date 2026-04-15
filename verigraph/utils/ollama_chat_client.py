"""Ollama chat client wrapper."""

from __future__ import annotations

import os
from typing import Any

import dotenv
from ollama import Client
from typing_extensions import override

from verigraph.utils.chat_client import ChatClient

dotenv.load_dotenv(".env", override=True)


class OllamaChatClient(ChatClient):
    """Ollama-backed multimodal chat client."""

    def __init__(
        self,
        model_name: str = "llava-llama3:8b-v1.1-fp16",
        result_parser=None,
        port: int = 11434,
    ) -> None:
        self.chat_history_buffer: str = ""
        self.messages: list[dict[str, Any]] = []
        self.prev_response: str | None = None
        self.result_parser = result_parser
        self.model_name: str = model_name
        self.client: Client = Client(host=f"http://localhost:{port}")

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
                {"role": "assistant", "content": self.prev_response},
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
        message: dict[str, Any] = {
            "role": "user",
            "content": prompt,
        }
        if image_paths:
            message["images"] = image_paths
        return message

    def _send_message(self, save_path: str | None = None) -> Any:
        response = self.client.chat(model=self.model_name, messages=self.messages)
        response_text = response["message"]["content"]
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
