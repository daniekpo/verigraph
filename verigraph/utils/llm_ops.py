"""Shared LLM evaluation helpers."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import Any

import dotenv
import networkx as nx
from PIL import Image as PILImage

from verigraph.core.iterative_planner import IterativePlanner
from verigraph.utils.common import full_parser, get_graph_img

dotenv.load_dotenv(".env", override=True)


def run_llm_task_saycan(
    base_prompt: str,
    instruction: str,
    g1: nx.DiGraph,
    g2: nx.DiGraph,
    is_stacking: bool = False,
    model: str = "gpt-4o",
    api: str | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Run the legacy SayCan-style prompt against a graph pair."""
    nodes_str = "[" + ", ".join([node for node in g1.nodes()]) + "]"
    steps = get_llm_result_for_prompt(
        model=model,
        result_parser=full_parser,
        prompt=base_prompt,
        placeholders=["<INSTRUCTION_HERE>", "<SCENE_DESCRIPTION_HERE>"],
        replacements=[instruction, nodes_str],
        api=api,
    )

    if is_stacking:
        plan_validator = IterativePlanner(
            g1, g2, check_parent_ready=False, compare_final_solution=False
        )
    else:
        plan_validator = IterativePlanner(
            g1, g2, check_parent_ready=True, compare_final_solution=True
        )

    is_valid, step, reason = plan_validator.is_valid_solution(steps)
    result_map = {
        "valid_solution": is_valid,
        "steps": steps,
        "fail_reason": reason.name if reason else None,
        "failed_at": step,
    }

    return is_valid, result_map


def process_baselines_result(
    results: list[tuple[tuple[bool, dict], tuple[str, str]] | None], output_path: str
) -> None:
    """Write baseline accuracy and per-pair outputs to disk."""
    output_map = {"summary": {}}

    total_pairs = 0
    total_correct = 0

    for result_pair in results:
        if result_pair is None:
            continue

        total_pairs += 1
        result, img_pair = result_pair

        total_correct += result[0]

        key = f"{img_pair[0]} {img_pair[1]}"
        output_map[key] = result[1]

    if total_pairs == 0:
        return

    accuracy = total_correct / total_pairs

    output_map["summary"] = {"accuracy": accuracy}

    with open(output_path, "w") as f:
        json.dump(output_map, f, indent=2)


def process_results(
    results: list[tuple[dict[str, Any], str] | None], output_path: str
) -> None:
    """Write evaluation results and summary accuracy to disk."""
    output_map = {"summary": {}}

    total_pairs = 0
    total_correct = 0
    total_correct_on_pred_goal = 0
    include_pred_accuracy = False

    for result_pair in results:
        if result_pair is None:
            continue

        total_pairs += 1
        result, task_id = result_pair

        total_correct += result["valid_solution"]
        if "valid_on_pred_goal" in result:
            include_pred_accuracy = True
            total_correct_on_pred_goal += result["valid_on_pred_goal"]

        output_map[task_id] = result

    if total_pairs == 0:
        return

    accuracy = total_correct / total_pairs
    accuracy_on_pred = total_correct_on_pred_goal / total_pairs

    output_map["summary"] = {
        "accuracy": accuracy,
    }
    if include_pred_accuracy:
        output_map["summary"]["accuracy_on_pred"] = accuracy_on_pred

    directory_path = os.path.dirname(output_path)
    os.makedirs(directory_path, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(output_map, f, indent=2)


def log_graph(
    img_path: str,
    g1: nx.DiGraph,
    g2: nx.DiGraph,
    experiment: str,
    post_fix: str = "",
) -> None:
    """Save an input image with two rendered scene graphs for debugging."""
    log_directory = os.path.join("./run_logs", "generated_graphs", experiment)
    os.makedirs(log_directory, exist_ok=True)

    img = PILImage.open(img_path)
    img.save(os.path.join(log_directory, os.path.basename(img_path)))

    g1_image = get_graph_img(g1)
    g2_image = get_graph_img(g2)

    combined_image = PILImage.new(
        "RGB",
        (
            img.width + g1_image.width + g2_image.width,
            max(img.height, g1_image.height, g2_image.height),
        ),
    )
    combined_image.paste(img, (0, 0))
    combined_image.paste(g1_image, (img.width, 0))
    combined_image.paste(g2_image, (img.width + g1_image.width, 0))

    # save combined image
    combined_image.save(
        os.path.join(
            log_directory, f"{os.path.basename(img_path)}_{post_fix}_combined.png"
        )
    )


def get_llm_result_for_prompt(
    model: str,
    result_parser: Callable[[str], Any] | None,
    prompt: str,
    placeholders: list[str],
    replacements: list[str],
    img_paths: list[str] | None = None,
    save_chat_history_path: str | None = None,
    api: str | None = None,
) -> Any:
    """Fill a prompt template, send it to the requested provider, and parse output."""
    if len(placeholders) != len(replacements):
        raise ValueError(
            "placeholders and replacements must have the same length: "
            f"{len(placeholders)} != {len(replacements)}"
        )

    for placeholder, replacement in zip(placeholders, replacements):
        prompt = prompt.replace(placeholder, replacement)

    if api == "google":
        from verigraph.utils.gemini_chat_client import GeminiChatClient

        client = GeminiChatClient(model_name=model, result_parser=result_parser)
    elif api == "ollama":
        from verigraph.utils.ollama_chat_client import OllamaChatClient

        client = OllamaChatClient(model_name=model, result_parser=result_parser)
    else:
        from verigraph.utils.chat_client import OpenAIChatClient

        api_key = os.environ.get("OPENAI_API_KEY")
        client = OpenAIChatClient(model, api_key, result_parser=result_parser)

    response = client.begin_chat(prompt, images=img_paths)

    if save_chat_history_path:
        client.save_chat(save_chat_history_path)

    return response
