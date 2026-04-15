import os
import time
import datetime
import logging

import dotenv
import hydra
from tqdm import tqdm

from verigraph.utils.common import (
    ensure_graph_plotting_available,
    get_scene_image_path,
    get_tasks,
    read_file_content,
)
from verigraph.utils.llm_ops import get_llm_result_for_prompt, process_results
from verigraph.utils.plan_execution import save_successful_plan
from verigraph.core.graph_utils import (
    get_graph_f1_score,
    is_matching_graphs,
    json_to_graph,
    graph_to_prompt_text_format,
    log_scene_graphs_complete,
)
from verigraph.core.parse import parse_llm_response_to_graph, parse_action_sequence
from verigraph.core.simple_plan_checker import SimplePlanChecker

_ = dotenv.load_dotenv(".env", override=True)

LOGGER = logging.getLogger(__name__)


def text_to_single_graph(text):
    sg_json = parse_llm_response_to_graph(text, "FINAL SCENE GRAPH")
    if sg_json is None:
        raise ValueError("Model response did not contain a FINAL SCENE GRAPH block.")
    return json_to_graph(sg_json)


def predict_scene_graph(
    img_path,
    global_objects,
    vlm_model,
    single_img_sg_prompt: str,
    api: str,
):
    predicted_sg = get_llm_result_for_prompt(
        model=vlm_model,
        result_parser=text_to_single_graph,
        prompt=single_img_sg_prompt,
        placeholders=["<GLOBAL_OBJECTS_HERE>"],
        replacements=[global_objects],
        img_paths=[img_path],
        api=api,
    )
    return predicted_sg


def get_action_sequence(text):
    action_sequence = parse_action_sequence(text, "Final Action Sequence")
    return action_sequence


def run_task_single_shot(
    prompt,
    pred_initial_sg,
    pred_goal_sg,
    is_stacking,
    gt_initial_sg,
    gt_goal_sg,
    save_chat_history_path,
    llm_model,
    api,
):
    graphs_str = graph_to_prompt_text_format(pred_initial_sg, title="Initial Graph")
    graphs_str += graph_to_prompt_text_format(pred_goal_sg, title="Final Graph")

    steps = get_llm_result_for_prompt(
        model=llm_model,
        result_parser=get_action_sequence,
        prompt=prompt,
        placeholders=["<GRAPHS_HERE>"],
        replacements=[graphs_str],
        save_chat_history_path=save_chat_history_path,
        api=api,
    )

    check_parent_ready = not is_stacking
    check_final_graph = not is_stacking

    planner = SimplePlanChecker(
        initial_sg=pred_initial_sg,
        goal_sg=gt_goal_sg,
        run_on=pred_initial_sg,
        check_parent_ready=check_parent_ready,
        compare_final_solution=check_final_graph,
    )

    is_valid, step, reason = planner.is_valid_plan(steps, is_stacking)
    valid_on_pred_goal, _, _ = planner.is_valid_plan(
        steps, is_stacking, alternate_goal=pred_goal_sg
    )
    final_graph = planner.get_current_state()

    f1_scores = ["N/A", "N/A"]
    goal_graph_accurate = "N/A"
    if gt_goal_sg is not None:
        f1_scores = get_graph_f1_score(gt_goal_sg, final_graph)
        goal_graph_accurate = is_matching_graphs(gt_goal_sg, pred_goal_sg)

    return {
        "valid_solution": is_valid,
        "valid_on_pred_goal": valid_on_pred_goal,
        "f1_score_nodes": f1_scores[0],
        "f1_score_edges": f1_scores[1],
        "steps": steps,
        "fail_reason": reason.name if reason else None,
        "failed_at": step,
        "initial_graph_accurate": is_matching_graphs(gt_initial_sg, pred_initial_sg),
        "goal_graph_accurate": goal_graph_accurate,
    }, final_graph


def run_tasks(cfg):
    paths = cfg.paths
    task_cfg = cfg.task
    models = cfg.models
    visualization = cfg.visualization

    ensure_graph_plotting_available(visualization.plot_graph_images)

    gt_sg_json = read_file_content(paths.gt_sg_path, is_json=True)
    global_objects = read_file_content(paths.global_objects_path)

    prompt = read_file_content(paths.one_shot_plan_prompt)
    sg_lang_pair_sgg_prompt = read_file_content(paths.sg_instruction_pair_prompt)

    root_img_dir = paths.scenes_dir

    task_name = task_cfg.task_name.lower()
    current_datetime = datetime.datetime.now().strftime("%m-%d--%H-%M")
    log_directory = os.path.join(
        paths.base_log_dir, "planning", task_name, current_datetime
    )
    chat_log_directory = os.path.join(log_directory, "chat")
    sg_log_directory = os.path.join(log_directory, "scene_graphs")
    plan_log_directory = os.path.join(log_directory, "plans")

    os.makedirs(log_directory, exist_ok=True)
    os.makedirs(chat_log_directory, exist_ok=True)
    os.makedirs(plan_log_directory, exist_ok=True)
    if visualization.plot_graph_images:
        os.makedirs(sg_log_directory, exist_ok=True)

    vlm_model = models.vlm_model
    llm_model = models.llm_model
    api = models.api

    single_img_sg_prompt = read_file_content(paths.single_img_sg_prompt)

    tasks = get_tasks(cfg)

    results = []
    for task in tqdm(tasks):
        img = task["initial"]
        img_path = get_scene_image_path(root_img_dir, img)
        task_id = task["id"]

        try:
            goal_img_path = None
            instruction = task["instruction"]
            gt_initial_sg = json_to_graph(gt_sg_json[img])
            is_stacking = task_name == "stacking"

            if task_name == "rearrange" or task_name == "kitchen_match":
                goal_key = task["goal"]
                gt_goal_sg = json_to_graph(gt_sg_json[goal_key])
                goal_img_path = get_scene_image_path(root_img_dir, goal_key)

                pred_initial_sg = predict_scene_graph(
                    img_path, global_objects, vlm_model, single_img_sg_prompt, api
                )
                pred_goal_sg = predict_scene_graph(
                    goal_img_path, global_objects, vlm_model, single_img_sg_prompt, api
                )
            else:
                pred_initial_sg = predict_scene_graph(
                    img_path, global_objects, vlm_model, single_img_sg_prompt, api
                )

                graphs_str = graph_to_prompt_text_format(pred_initial_sg)
                pred_goal_sg = get_llm_result_for_prompt(
                    model=llm_model,
                    result_parser=text_to_single_graph,
                    prompt=sg_lang_pair_sgg_prompt,
                    placeholders=[
                        "<INITIAL_SG_HERE>",
                        "<INSTRUCTION_HERE>",
                    ],
                    replacements=[graphs_str, instruction],
                    save_chat_history_path=os.path.join(
                        chat_log_directory, f"{task_id}-sg-goal.md"
                    ),
                    api=api,
                )

                gt_goal_sg = (
                    None if is_stacking else json_to_graph(gt_sg_json[task["goal"]])
                )

            save_chat_history_path = os.path.join(
                chat_log_directory, f"{task_id}-planning.md"
            )
            result, final_graph = run_task_single_shot(
                prompt=prompt,
                pred_initial_sg=pred_initial_sg,
                pred_goal_sg=pred_goal_sg,
                is_stacking=is_stacking,
                gt_initial_sg=gt_initial_sg,
                gt_goal_sg=gt_goal_sg,
                save_chat_history_path=save_chat_history_path,
                llm_model=llm_model,
                api=api,
            )

            if result["valid_solution"]:
                save_successful_plan(
                    result["steps"],
                    os.path.join(
                        plan_log_directory, f"task_{task_id}_successful_plan.txt"
                    ),
                )

            if visualization.plot_graph_images:
                log_graph_path = os.path.join(sg_log_directory, f"{task_id}-sgs.png")
                log_scene_graphs_complete(
                    initial_img_path=img_path,
                    gt_initial_sg=gt_initial_sg,
                    pred_initial_sg=pred_initial_sg,
                    goal_img_path=goal_img_path,
                    gt_goal_sg=gt_goal_sg,
                    pred_goal_sg=pred_goal_sg,
                    final_sg=final_graph,
                    save_path=log_graph_path,
                )

            results.append((result, str(task_id)))
        except KeyError:
            LOGGER.exception(
                "Failed to execute task id %s due to missing data.", task_id
            )
        except Exception:
            LOGGER.exception("Failed to execute task id %s.", task_id)

    results_json_path = os.path.join(log_directory, "results.json")
    process_results(results, output_path=results_json_path)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    for run_idx in range(cfg.task.num_runs):
        run_tasks(cfg)
        if cfg.task.num_runs > 1 and run_idx < cfg.task.num_runs - 1:
            time.sleep(cfg.task.sleep_between_runs_mins * 60)


if __name__ == "__main__":
    main()
