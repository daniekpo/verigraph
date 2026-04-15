import os
import datetime
import time
import logging

import dotenv
import hydra
from tqdm import tqdm

from verigraph.utils.common import get_tasks, read_file_content
from verigraph.core.graph_utils import get_graph_f1_score, json_to_graph
from verigraph.utils.llm_ops import get_llm_result_for_prompt, process_results
from verigraph.core.parse import parse_action_sequence
from verigraph.core.simple_plan_checker import SimplePlanChecker


def get_action_sequence(text):
    return parse_action_sequence(text, "Final Action Sequence")


dotenv.load_dotenv(".env", override=True)

LOGGER = logging.getLogger(__name__)


def run_task(
    prompt,
    instruction,
    gt_initial_sg,
    gt_goal_sg,
    is_stacking,
    save_chat_history_path,
    llm_model,
    api,
):
    nodes_str = "[" + ", ".join([node for node in gt_initial_sg.nodes()]) + "]"
    steps = get_llm_result_for_prompt(
        model=llm_model,
        result_parser=get_action_sequence,
        prompt=prompt,
        placeholders=["<INSTRUCTION_HERE>", "<SCENE_DESCRIPTION_HERE>"],
        replacements=[instruction, nodes_str],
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


def run_tasks(cfg):
    paths = cfg.paths
    task_cfg = cfg.task
    models = cfg.models

    task_name = task_cfg.task_name.lower()
    current_datetime = datetime.datetime.now().strftime("%m-%d--%H-%M")

    log_directory = os.path.join(
        paths.base_log_dir, "saycan", task_name, current_datetime
    )
    chat_log_directory = os.path.join(log_directory, "chat")
    os.makedirs(log_directory, exist_ok=True)
    os.makedirs(chat_log_directory, exist_ok=True)

    saycan_prompt = read_file_content(paths.saycan_prompt)
    gt_sg_json = read_file_content(paths.gt_sg_path, is_json=True)

    tasks = get_tasks(cfg)
    llm_model = models.llm_model
    api = models.api
    results = []

    for task in tqdm(tasks):
        img = task["initial"]
        task_id = task["id"]

        try:
            instruction = task["instruction"]
            gt_initial_sg = json_to_graph(gt_sg_json[img])
            is_stacking = task_name == "stacking"

            gt_goal_sg = (
                json_to_graph(gt_sg_json[task["goal"]]) if not is_stacking else None
            )

            save_chat_history_path = os.path.join(
                chat_log_directory, f"{task_id}-planning.md"
            )
            result, _ = run_task(
                prompt=saycan_prompt,
                instruction=instruction,
                gt_initial_sg=gt_initial_sg,
                gt_goal_sg=gt_goal_sg,
                is_stacking=is_stacking,
                save_chat_history_path=save_chat_history_path,
                llm_model=llm_model,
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
        run_tasks(cfg)
        if cfg.task.num_runs > 1 and run_idx < cfg.task.num_runs - 1:
            time.sleep(cfg.task.sleep_between_runs_mins * 60)


if __name__ == "__main__":
    main()
