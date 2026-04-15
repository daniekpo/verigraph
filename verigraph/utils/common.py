"""Shared file, task, parsing, and graph-plotting helpers."""

from __future__ import annotations

import importlib.util
import json
import logging
import random
import re
import shutil
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
from PIL import Image

LOGGER = logging.getLogger(__name__)


def get_tasks(cfg: Any) -> list[dict[str, Any]]:
    """Load task definitions and apply Hydra task filters."""
    task = cfg.task
    tasks = read_file_content(task.tasks_file, is_json=True)

    task_ids = task.get("task_ids")
    if task_ids is not None and len(task_ids) > 0:
        task_ids = set(int(x) for x in task_ids)
        return [t for t in tasks if int(t["id"]) in task_ids]

    tasks = [t for t in tasks if t["task_type"] == task.task_name]

    if task.get("difficulty"):
        tasks = [t for t in tasks if t["difficulty"] == task.difficulty]

    n_tasks = task.n_tasks
    if n_tasks and n_tasks > 0:
        n_tasks = min(n_tasks, len(tasks))
        if task.shuffle:
            tasks = random.sample(tasks, n_tasks)
        else:
            tasks = tasks[:n_tasks]

    return tasks


def read_file_content(file_path: str | Path, is_json: bool = False) -> Any:
    """Read plain text or JSON content from disk."""
    with open(file_path, "r") as f:
        return json.load(f) if is_json else f.read()


def get_scene_image_path(root_img_dir: str, scene_key: str) -> str:
    """Return the image path for a scene key.

    Args:
        root_img_dir: Root directory containing scene subdirectories.
        scene_key: Scene identifier such as ``blocks/blocks_2``.

    Returns:
        Absolute or relative path to the corresponding JPEG image.
    """
    image_path = Path(root_img_dir, f"{scene_key}.jpeg")
    if image_path.exists():
        return str(image_path)

    side_view_path = Path(root_img_dir, f"{scene_key}_side.jpeg")
    if side_view_path.exists():
        return str(side_view_path)

    return str(image_path)


def full_parser(response: str) -> list[str]:
    """Extract function-style operations from an LLM response."""
    return re.findall(r"\w+\(.*?\)", response)


def ensure_graph_plotting_available(
    plot_graph_images: bool, layout: str = "dot"
) -> None:
    """Validate optional scene-graph plotting dependencies.

    Args:
        plot_graph_images: Whether graph image rendering is enabled.
        layout: Graphviz layout program used for rendering.

    Raises:
        RuntimeError: If graph plotting is enabled but required dependencies
            are not available.
    """
    if not plot_graph_images:
        return

    if importlib.util.find_spec("pygraphviz") is None:
        raise RuntimeError(
            "visualization.plot_graph_images=true requires pygraphviz. "
            "Install pygraphviz or run with visualization.plot_graph_images=false."
        )

    if shutil.which(layout) is None:
        raise RuntimeError(
            f"visualization.plot_graph_images=true requires the Graphviz "
            f"'{layout}' executable on PATH. Install Graphviz or run with "
            "visualization.plot_graph_images=false."
        )


def get_graph_img(
    graph: nx.DiGraph,
    layout: str = "dot",
    style: str | None = None,
) -> Image.Image:
    """Render a NetworkX graph to a PIL image through Graphviz."""
    a = nx.nx_agraph.to_agraph(graph)
    a.layout(prog=layout)  # circo, dot
    if style:
        a.node_attr["style"] = style

    img = a.draw(format="png")
    return Image.open(BytesIO(img))


def plot_graph(g, layout="dot"):
    img = get_graph_img(g, layout)
    plt.imshow(img)
    plt.axis("off")
    plt.show()


def plot_graphs_side_by_side(g1, g2, layout="dot", save_path=None, mid_offset=0):
    g1_img = get_graph_img(g1, layout)
    g2_img = get_graph_img(g2, layout)

    _, axs = plt.subplots(1, 2, figsize=(10, 5))

    axs[0].imshow(g1_img)
    axs[0].axis("off")
    axs[0].set_title("G1")

    axs[0].axvline(x=g1_img.size[0] + mid_offset, color="black", linewidth=2)

    axs[1].imshow(g2_img)
    axs[1].axis("off")
    axs[1].set_title("G2")

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path)
    else:
        plt.show()


def get_edge_dict(graph) -> dict:
    """Returns a dictionary describing edges in the graph.

    Returns:
        dict: a dictionary of the graph edges
    """
    adj = {}
    for edge in graph.edges():
        if edge[0] not in adj:
            adj[edge[0]] = []
        adj[edge[0]].append(edge[1])

    return adj


def plot_two_images(img1, img2, out_path, title=""):
    # Create figure with 1 row, 2 columns
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))  # adjust figsize as needed

    # Show first image
    axes[0].imshow(img1)
    axes[0].axis("off")

    # Show second image
    axes[1].imshow(img2)
    axes[1].axis("off")

    # Title centered above both
    fig.suptitle(title, fontsize=16)

    # Save combined image
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
