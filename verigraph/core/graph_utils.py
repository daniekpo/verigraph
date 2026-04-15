"""Scene-graph conversion, comparison, and visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from PIL import Image

plt.switch_backend("agg")

from verigraph.utils.common import get_graph_img  # noqa: E402


def is_matching_graphs(gt_sg: nx.DiGraph, predicted_sg: nx.DiGraph) -> bool:
    """Return whether two scene graphs have identical nodes and edges."""
    gt_sg_nodes = set(gt_sg.nodes)
    predicted_sg_nodes = set(predicted_sg.nodes)
    has_correct_nodes = gt_sg_nodes == predicted_sg_nodes

    gt_sg_edges = set(gt_sg.edges)
    predicted_sg_edges = set(predicted_sg.edges)
    has_correct_edges = gt_sg_edges == predicted_sg_edges

    return has_correct_nodes and has_correct_edges


def _calculate_f1_score(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> float:
    if true_positives == 0:
        return 1.0 if false_positives == 0 and false_negatives == 0 else 0.0

    precision = true_positives / (true_positives + false_positives)
    recall = true_positives / (true_positives + false_negatives)
    return 2 * precision * recall / (precision + recall)


def get_graph_f1_score(
    gt_sg: nx.DiGraph, predicted_sg: nx.DiGraph
) -> tuple[float, float]:
    """Return node-level and edge-level F1 scores for two scene graphs."""
    gt_sg_nodes = set(gt_sg.nodes)
    predicted_sg_nodes = set(predicted_sg.nodes)

    fp_nodes = predicted_sg_nodes - gt_sg_nodes
    fn_nodes = gt_sg_nodes - predicted_sg_nodes
    tp_nodes = gt_sg_nodes.intersection(predicted_sg_nodes)
    f1_score_nodes = _calculate_f1_score(len(tp_nodes), len(fp_nodes), len(fn_nodes))

    gt_sg_edges = set(gt_sg.edges)
    predicted_sg_edges = set(predicted_sg.edges)

    tp_edges = gt_sg_edges.intersection(predicted_sg_edges)
    fp_edges = predicted_sg_edges - gt_sg_edges
    fn_edges = gt_sg_edges - predicted_sg_edges
    f1_score_edges = _calculate_f1_score(len(tp_edges), len(fp_edges), len(fn_edges))

    return f1_score_nodes, f1_score_edges


def json_to_graph(json_obj: dict[str, list[str]]) -> nx.DiGraph:
    """Convert the release JSON scene-graph format into a NetworkX graph."""
    nodes = json_obj["nodes"]
    nodes = [(node, {"label": node}) for node in nodes]

    relations = json_obj["relations"]
    edges = []

    for rel in relations:
        sub, label, obj = rel.split(",")
        # Reverse the order of the relations for our internal representation
        edges.append((obj.strip(), sub.strip(), {"label": label}))

    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)

    return graph


def graph_to_prompt_text_format(
    graph: nx.DiGraph,
    title: str | None = None,
    relations_only: bool = False,
) -> str:
    """Convert a scene graph into the prompt format used by planning prompts."""
    sections: list[str] = []
    if title is not None:
        sections.append(f"#### {title}")

    if not relations_only:
        node_entries: list[str] = []
        for node, attr in graph.nodes(data=True):
            node_attributes = {
                key: value for key, value in attr.items() if key != "label"
            }
            node_entries.append(f"{node}: {node_attributes}")
        sections.append(f"Nodes: {', '.join(node_entries)}")

    relation_entries: list[str] = []
    for src, node, attr in graph.edges(data=True):
        label = attr["label"] if "label" in attr else "on"
        # the relation is reversed in our internal representation
        relation_entries.append(f"({node}, {label}, {src})")

    sections.append(f"Relations: {', '.join(relation_entries)}")
    return "\n".join(sections) + "\n"


def get_error_labelled_graph_img(
    gt_graph: nx.DiGraph,
    pred_graph: nx.DiGraph,
) -> Image.Image:
    """Render a predicted graph with correct, extra, and missing elements colored."""
    draw_graph = nx.DiGraph()

    gt_sg_nodes = set(gt_graph.nodes)
    gt_sg_edges = set(gt_graph.edges)

    for node in pred_graph.nodes:
        if node in gt_sg_nodes:
            draw_graph.add_node(node, fillcolor="green", color="green")
        else:
            draw_graph.add_node(node, fillcolor="red", color="red")

    for edge in pred_graph.edges:
        if edge in gt_sg_edges:
            draw_graph.add_edge(edge[0], edge[1], fillcolor="green", color="green")
        else:
            draw_graph.add_edge(edge[0], edge[1], fillcolor="red", color="red")

    for node in gt_sg_nodes:
        if node not in pred_graph.nodes:
            draw_graph.add_node(node, fillcolor="blue", color="blue")

    for edge in gt_sg_edges:
        if edge not in pred_graph.edges:
            draw_graph.add_edge(edge[0], edge[1], fillcolor="blue", color="blue")

    return get_graph_img(draw_graph, style="filled")


def set_axis_image(axis: Any, image: Image.Image | np.ndarray, title: str) -> None:
    axis.imshow(image)
    axis.axis("off")
    axis.set_title(title, fontsize=6)


def log_scene_graphs_complete(
    initial_img_path: str | Path,
    gt_initial_sg: nx.DiGraph,
    pred_initial_sg: nx.DiGraph,
    goal_img_path: str | Path | None,
    gt_goal_sg: nx.DiGraph | None,
    pred_goal_sg: nx.DiGraph,
    final_sg: nx.DiGraph,
    save_path: str | Path,
) -> None:
    """Save a diagnostic panel for initial, goal, predicted, and final graphs."""
    if gt_goal_sg is None or goal_img_path is None:
        log_scene_graphs_no_gt_goal(
            initial_img_path,
            gt_initial_sg,
            pred_initial_sg,
            pred_goal_sg,
            final_sg,
            save_path,
        )
        return

    initial_img = Image.open(initial_img_path)
    black_image = np.zeros((initial_img.height, initial_img.width, 3), dtype=np.uint8)
    goal_img = Image.open(goal_img_path) if goal_img_path else black_image

    _, axs = plt.subplots(3, 3, dpi=300)
    set_axis_image(axs[0, 0], initial_img, "Initial image")
    set_axis_image(axs[0, 1], get_graph_img(gt_initial_sg), "GT initial sg")
    set_axis_image(
        axs[0, 2],
        get_error_labelled_graph_img(gt_initial_sg, pred_initial_sg),
        "Predicted initial sg",
    )

    set_axis_image(axs[1, 0], goal_img, "Goal image")
    set_axis_image(axs[1, 1], get_graph_img(gt_goal_sg), "Goal GT Scene Graph")
    set_axis_image(
        axs[1, 2],
        get_error_labelled_graph_img(gt_goal_sg, pred_goal_sg),
        "Predicted goal sg",
    )

    set_axis_image(axs[2, 0], goal_img, "Goal image")
    set_axis_image(
        axs[2, 1],
        get_graph_img(gt_goal_sg),
        "Goal sg",
    )
    set_axis_image(
        axs[2, 2],
        get_error_labelled_graph_img(gt_goal_sg, final_sg),
        "Final sg vs gt goal sg",
    )

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def log_scene_graphs_no_gt_goal(
    initial_img_path: str | Path,
    gt_initial_sg: nx.DiGraph,
    pred_initial_sg: nx.DiGraph,
    pred_goal_sg: nx.DiGraph,
    final_sg: nx.DiGraph,
    save_path: str | Path,
) -> None:
    """Save a diagnostic panel when no ground-truth goal image/graph exists."""
    initial_img = Image.open(initial_img_path)
    black_image = np.zeros((initial_img.height, initial_img.width, 3), dtype=np.uint8)

    _, axs = plt.subplots(2, 3, dpi=300)
    set_axis_image(axs[0, 0], initial_img, "Initial image")
    set_axis_image(axs[0, 1], get_graph_img(gt_initial_sg), "GT initial sg")
    set_axis_image(
        axs[0, 2],
        get_error_labelled_graph_img(gt_initial_sg, pred_initial_sg),
        "Predicted initial sg",
    )

    set_axis_image(axs[1, 0], black_image, "No Goal image")
    set_axis_image(axs[1, 1], get_graph_img(pred_goal_sg), "Predicted goal sg")
    set_axis_image(
        axs[1, 2],
        get_error_labelled_graph_img(pred_goal_sg, final_sg),
        "Final sg vs predicted goal",
    )

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
