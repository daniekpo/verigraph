import os
import datetime
import json
import time
import logging

import dotenv
import hydra
from tqdm import tqdm

from verigraph.utils.common import get_scene_image_path, get_tasks, read_file_content
from verigraph.core.graph_utils import get_graph_f1_score, json_to_graph
from verigraph.utils.llm_ops import get_llm_result_for_prompt
from verigraph.core.parse import parse_action_sequence
from verigraph.core.simple_plan_checker import SimplePlanChecker

dotenv.load_dotenv(".env", override=True)

LOGGER = logging.getLogger(__name__)


def process_results(results, output_path):
    output_map = {"summary": {}}

    total_pairs = 0
    total_correct = 0

    for result_pair in results:
        if result_pair is None:
            continue

        total_pairs += 1
        result, task_id = result_pair

        total_correct += result["valid_solution"]

        output_map[task_id] = result

    if total_pairs == 0:
        return

    accuracy = total_correct / total_pairs
    output_map["summary"] = {"accuracy": accuracy}

    with open(output_path, "w") as f:
        json.dump(output_map, f)


def get_action_sequence(text):
    action_sequence = parse_action_sequence(text, "Final Action Sequence")
    return action_sequence


def run_task(
    prompt,
    images,
    instruction,
    gt_initial_sg,
    gt_goal_sg,
    is_stacking,
    save_chat_history_path,
    vlm_model,
    api,
):
    steps = get_llm_result_for_prompt(
        model=vlm_model,
        result_parser=get_action_sequence,
        prompt=prompt,
        placeholders=["<INSTRUCTION_HERE>"],
        replacements=[instruction],
        img_paths=images,
        save_chat_history_path=save_chat_history_path,
        api=api,
    )

    check_parent_ready = not is_stacking
    check_final_graph = not is_stacking

    planner = SimplePlanChecker(
        initial_sg=gt_initial_sg,
        goal_sg=gt_goal_sg,
        run_on=gt_initial_sg,
        check_parent_ready=check_parent_ready,
        compare_final_solution=check_final_graph,
    )

    is_valid, step, reason = planner.is_valid_plan(steps, is_stacking)
    final_graph = planner.get_current_state()

    f1_scores = ["N/A", "N/A"]
    if gt_goal_sg is not None:
        f1_scores = get_graph_f1_score(gt_goal_sg, final_graph)

    return {
        "valid_solution": is_valid,
        "f1_score_nodes": f1_scores[0],
        "f1_score_edges": f1_scores[1],
        "steps": steps,
        "fail_reason": reason.name if reason else None,
        "failed_at": step,
    }, final_graph


def run_vila(cfg):
    paths = cfg.paths
    task_cfg = cfg.task
    models = cfg.models

    task_name = task_cfg.task_name.lower()
    current_datetime = datetime.datetime.now().strftime("%m-%d--%H-%M")

    log_directory = os.path.join(
        paths.base_log_dir, "vila", task_name, current_datetime
    )
    chat_log_directory = os.path.join(log_directory, "chat")
    os.makedirs(log_directory, exist_ok=True)
    os.makedirs(chat_log_directory, exist_ok=True)

    root_img_dir = paths.scenes_dir
    img_img_pair_prompt = read_file_content(paths.vila_img_img_pair)
    img_lang_pair_prompt = read_file_content(paths.vila_img_language_pair)
    gt_sg_json = read_file_content(paths.gt_sg_path, is_json=True)
    global_objects = read_file_content(paths.global_objects_path)

    img_lang_pair_prompt = img_lang_pair_prompt.replace(
        "<GLOBAL_OBJECTS_HERE>", global_objects
    )
    img_img_pair_prompt = img_img_pair_prompt.replace(
        "<GLOBAL_OBJECTS_HERE>", global_objects
    )

    tasks = get_tasks(cfg)
    vlm_model = models.vlm_model
    api = models.api
    results = []

    for task in tqdm(tasks):
        img = task["initial"]
        img_path = get_scene_image_path(root_img_dir, img)
        task_id = task["id"]

        try:
            instruction = task["instruction"]
            gt_initial_sg = json_to_graph(gt_sg_json[img])
            is_stacking = task_name == "stacking"

            if task_name == "rearrange" or task_name == "kitchen_match":
                prompt = img_img_pair_prompt
                goal_key = task["goal"]
                gt_goal_sg = json_to_graph(gt_sg_json[goal_key])
                goal_image_path = get_scene_image_path(root_img_dir, goal_key)
                images = [img_path, goal_image_path]
            else:
                prompt = img_lang_pair_prompt
                images = [img_path]
                gt_goal_sg = (
                    json_to_graph(gt_sg_json[task["goal"]]) if not is_stacking else None
                )

            save_chat_history_path = os.path.join(
                chat_log_directory, f"{task_id}-planning.md"
            )
            result, _ = run_task(
                prompt=prompt,
                images=images,
                instruction=instruction,
                gt_initial_sg=gt_initial_sg,
                gt_goal_sg=gt_goal_sg,
                is_stacking=is_stacking,
                save_chat_history_path=save_chat_history_path,
                vlm_model=vlm_model,
                api=api,
            )

            results.append((result, str(task_id)))
        except Exception:
            LOGGER.exception("Failed to execute task %s.", task_id)

    results_json_path = os.path.join(log_directory, "results.json")
    process_results(results, results_json_path)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    for run_idx in range(cfg.task.num_runs):
        run_vila(cfg)
        if cfg.task.num_runs > 1 and run_idx < cfg.task.num_runs - 1:
            time.sleep(cfg.task.sleep_between_runs_mins * 60)


if __name__ == "__main__":
    main()
