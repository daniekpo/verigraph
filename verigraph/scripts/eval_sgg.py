import datetime
import json
import logging
import os

import dotenv
import hydra
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx
import PIL.Image as PILImage
from networkx.readwrite import json_graph
from tqdm import tqdm

from verigraph.core.graph_utils import (
    get_error_labelled_graph_img,
    get_graph_f1_score,
    json_to_graph,
)
from verigraph.core.parse import parse_llm_response_to_graph
from verigraph.utils.common import (
    ensure_graph_plotting_available,
    get_graph_img,
    get_scene_image_path,
    read_file_content,
)
from verigraph.utils.llm_ops import get_llm_result_for_prompt

dotenv.load_dotenv(".env", override=True)

LOGGER = logging.getLogger(__name__)


def validate_sgg_runtime(api: str) -> None:
    """Validate provider-specific runtime requirements before evaluation."""
    required_env_by_api = {
        "gpt": "OPENAI_API_KEY",
        "google": "GOOGLE_API_KEY",
    }

    required_env = required_env_by_api.get(api)
    if required_env and not os.environ.get(required_env):
        raise EnvironmentError(
            f"{required_env} is required when sgg.api={api!r}. "
            "Add it to the project .env file or export it in your shell."
        )


def compare_graphs(
    gt_sg: nx.DiGraph, predicted_sg: nx.DiGraph
) -> tuple[float, float, bool]:
    gt_sg_nodes = set(gt_sg.nodes)
    predicted_sg_nodes = set(predicted_sg.nodes)
    has_correct_nodes = gt_sg_nodes == predicted_sg_nodes

    gt_sg_edges = set(gt_sg.edges)
    predicted_sg_edges = set(predicted_sg.edges)
    has_correct_edges = gt_sg_edges == predicted_sg_edges

    f1_score_nodes, f1_score_edges = get_graph_f1_score(gt_sg, predicted_sg)

    return f1_score_nodes, f1_score_edges, (has_correct_nodes and has_correct_edges)


def set_axis_image(axis, image, title):
    axis.imshow(image)
    axis.axis("off")
    axis.set_title(title, fontsize=6)


def log_scene_graphs(
    img_path,
    gt_sg,
    predicted_sg,
    log_directory,
):
    initial_img = PILImage.open(img_path)
    filename = os.path.basename(img_path)

    _, axs = plt.subplots(1, 3, dpi=300)
    set_axis_image(axs[0], initial_img, filename)
    set_axis_image(axs[1], get_graph_img(gt_sg), "Ground truth sg")
    set_axis_image(
        axs[2],
        get_error_labelled_graph_img(gt_sg, predicted_sg),
        "Predicted initial sg",
    )

    save_path = os.path.join(log_directory, f"{filename}.png")

    plt.savefig(save_path, bbox_inches="tight")
    plt.close()


def text_to_graphs(text):
    graph_json = parse_llm_response_to_graph(text, "FINAL SCENE GRAPH")
    if graph_json is None:
        raise ValueError("Model response did not contain a FINAL SCENE GRAPH block.")
    return json_to_graph(graph_json)


def eval_sg_gen(cfg):
    paths = cfg.paths
    sgg = cfg.sgg
    visualization = cfg.visualization

    api = sgg.api
    scene = sgg.scene
    model = sgg.model

    validate_sgg_runtime(api)
    ensure_graph_plotting_available(visualization.plot_graph_images)

    current_datetime = datetime.datetime.now().strftime("%m-%d--%H-%M-%S")
    base_path = paths.scenes_dir
    log_directory = os.path.join(paths.base_log_dir, "sg_gen", api, current_datetime)
    os.makedirs(log_directory, exist_ok=True)

    scene_graphs = read_file_content(paths.gt_sg_path, is_json=True)
    prompt = read_file_content(paths.single_img_sg_prompt)
    global_objects = read_file_content(paths.global_objects_path)

    predicted_graphs = {}

    n = 0
    total_f1_edges = 0
    total_f1_nodes = 0
    total_all_correct = 0

    keys = scene_graphs.keys()
    keys = [key for key in keys if key.startswith(scene)]

    for key in tqdm(keys):
        gt_sg_json = scene_graphs[key]
        gt_sg = json_to_graph(gt_sg_json)
        img_path = get_scene_image_path(base_path, key)

        try:
            predicted_sg = get_llm_result_for_prompt(
                model=model,
                result_parser=text_to_graphs,
                prompt=prompt,
                placeholders=["<GLOBAL_OBJECTS_HERE>"],
                replacements=[global_objects],
                img_paths=[img_path],
                api=api,
            )

            predicted_graphs[key] = json_graph.node_link_data(
                predicted_sg, edges="links"
            )
            f1_nodes, f1_edges, is_correct = compare_graphs(gt_sg, predicted_sg)
            total_f1_edges += f1_edges
            total_f1_nodes += f1_nodes
            total_all_correct += is_correct
            n += 1

            if visualization.plot_graph_images:
                log_scene_graphs(img_path, gt_sg, predicted_sg, log_directory)
        except Exception:
            LOGGER.exception("Failed to generate a scene graph for %s.", key)

    with open(os.path.join(log_directory, "pred_sg.json"), "w") as f:
        json.dump(predicted_graphs, f)

    if n == 0:
        LOGGER.warning(
            "No scene-graph keys matched prefix %r. Check paths.scenes_dir and "
            "paths.gt_sg_path.",
            scene,
        )
        return

    average_edge_f1 = total_f1_edges / n
    average_node_f1 = total_f1_nodes / n
    average_score = (average_edge_f1 + average_node_f1) / 2

    with open(os.path.join(log_directory, f"score_{scene}.txt"), "w") as f:
        _ = f.write(f"Average F1 score for edges: {average_edge_f1}\n")
        _ = f.write(f"Average F1 score for nodes: {average_node_f1}\n")
        _ = f.write(f"Average F1 score: {average_score}\n")
        _ = f.write(
            f"{total_all_correct}/{n} fully correct. Accuracy: {total_all_correct / n}"
        )


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    allowed = ("tableware", "kitchen", "blocks")
    if cfg.sgg.scene not in allowed:
        raise ValueError(f"sgg.scene must be one of {allowed}, got {cfg.sgg.scene!r}")
    eval_sg_gen(cfg)


if __name__ == "__main__":
    main()
