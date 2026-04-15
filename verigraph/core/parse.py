"""Utilities for parsing LLM outputs into graphs and action sequences."""

from __future__ import annotations

import re


def parse_llm_response_to_graph(
    text: str, graph_title: str
) -> dict[str, list[str]] | None:
    """Extract a scene graph block from model output.

    Args:
        text: Full model response.
        graph_title: Section header preceding the graph block.

    Returns:
        Parsed graph dictionary with ``nodes`` and ``relations`` keys, or
        ``None`` when the expected graph block is missing.
    """
    title_pattern = re.compile(
        rf"{re.escape(graph_title)}.*?<start_graph>(.*?)<end_graph>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    title_block = title_pattern.search(text)
    if title_block is None:
        return None

    graph_content = title_block.group(1)
    nodes_match = re.search(r"Nodes:\s*([^\n]+)", graph_content)
    nodes = (
        [node.strip() for node in nodes_match.group(1).split(",") if node.strip()]
        if nodes_match
        else []
    )

    relations: list[str] = []
    for match in re.finditer(r"<([^>]+)>", graph_content):
        parts = [part.strip() for part in match.group(1).split(",")]
        if len(parts) != 3:
            continue

        subject, label, obj = parts
        relations.append(f"{subject}, {label}, {obj}")

    return {"nodes": nodes, "relations": relations}


def parse_action_sequence(text: str, title: str) -> list[str]:
    """Extract a normalized action list from model output."""
    pattern = re.compile(
        rf"{re.escape(title)}.*?<begin_action_sequence>(.*?)<end_action_sequence>",
        flags=re.DOTALL | re.IGNORECASE,
    )
    action_sequence_match = pattern.search(text)
    if action_sequence_match is None:
        return []

    action_sequence = action_sequence_match.group(1)
    actions = re.split(r"\n\d*\.\s*|\n", action_sequence)
    return [action.strip().lower() for action in actions if action.strip()]
