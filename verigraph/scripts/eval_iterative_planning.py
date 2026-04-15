import datetime
import json
import logging
import os
import pprint
import re
from functools import partial

import dotenv
import hydra
import networkx as nx
from tqdm import tqdm

from verigraph.core.graph_utils import (
    get_graph_f1_score,
    graph_to_prompt_text_format,
    is_matching_graphs,
    json_to_graph,
    log_scene_graphs_complete,
)
from verigraph.core.parse import parse_llm_response_to_graph, parse_action_sequence
from verigraph.core.simple_plan_checker import SimplePlanChecker
from verigraph.utils.common import (
    ensure_graph_plotting_available,
    get_scene_image_path,
    get_tasks,
    read_file_content,
)
from verigraph.utils.llm_ops import get_llm_result_for_prompt, process_results
from verigraph.utils.plan_execution import execute_plan_actions, save_successful_plan
from verigraph.utils.robot_client import RobotClient

_ = dotenv.load_dotenv(".env", override=True)

LOGGER = logging.getLogger(__name__)


def get_graph_relations(graph: nx.DiGraph) -> list[str]:
    result = []
    for src, node, attr in graph.edges(data=True):
        label = attr["label"] if "label" in attr else "on"
        # the relation is reversed in our internal representation
        result.append(f"{node}, {label}, {src}")
    return result


def get_prompt_log_path(cfg) -> str:
    base_log_dir = cfg.paths.iterative_scratch_log_dir
    os.makedirs(base_log_dir, exist_ok=True)

    current_time = datetime.datetime.now()
    minutes = current_time.minute
    seconds = current_time.second
    milliseconds = int(current_time.microsecond / 1000)
    log_path = os.path.join(base_log_dir, f"{minutes}-{seconds}-{milliseconds}")
    return log_path


def get_action_sequence(text: str, cfg):
    log_path = get_prompt_log_path(cfg)
    with open(f"{log_path}-response.md", "w") as f:
        _ = f.write(text)

    action_sequence = parse_action_sequence(text, "Next Action Sequence")
    return action_sequence, bool(re.search(r"<PLAN_COMPLETED>", text)), log_path


def text_to_single_graph(text):
    sg_json = parse_llm_response_to_graph(text, "FINAL SCENE GRAPH")
    if sg_json is None:
        raise ValueError("Model response did not contain a FINAL SCENE GRAPH block.")
    return json_to_graph(sg_json)


def predict_scene_graph(
    img_path,
    global_objects,
    cfg,
    single_img_sg_prompt: str,
    save_path=None,
):
    predicted_sg = get_llm_result_for_prompt(
        model=cfg.models.vlm_model,
        result_parser=text_to_single_graph,
        prompt=single_img_sg_prompt,
        placeholders=["<GLOBAL_OBJECTS_HERE>"],
        replacements=[global_objects],
        img_paths=[img_path],
        save_chat_history_path=save_path,
        api=cfg.models.api,
    )
    return predicted_sg


def run_task_single_shot(
    prompt,
    pred_initial_sg,
    pred_goal_sg,
    is_stacking,
    gt_initial_sg,
    gt_goal_sg,
    task_id,
    chat_log_directory,
    full_cfg,
    robot_client: RobotClient | None = None,
):
    save_chat_history_path = os.path.join(chat_log_directory, f"{task_id}.md")
    graphs_str = graph_to_prompt_text_format(pred_initial_sg, title="Initial Graph")
    graphs_str += graph_to_prompt_text_format(pred_goal_sg, title="Final Graph")
    validation_goal_sg = gt_goal_sg or pred_goal_sg

    seq_parser = partial(get_action_sequence, cfg=full_cfg)
    steps, _, _ = get_llm_result_for_prompt(
        model=full_cfg.models.llm_model,
        result_parser=seq_parser,
        prompt=prompt,
        placeholders=["<GRAPHS_HERE>"],
        replacements=[graphs_str],
        save_chat_history_path=save_chat_history_path,
        api=full_cfg.models.api,
    )

    check_parent_ready = not is_stacking
    check_final_graph = not is_stacking

    planner = SimplePlanChecker(
        initial_sg=pred_initial_sg,
        goal_sg=validation_goal_sg,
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

    if robot_client is not None and is_valid:
        execute_plan_actions(
            steps,
            robot_client=robot_client,
            max_retries=full_cfg.execution.max_retries,
        )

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


def run_task_iterative(
    prompt,
    pred_initial_sg,
    pred_goal_sg,
    is_stacking,
    gt_initial_sg,
    gt_goal_sg,
    task_id,
    chat_log_directory,
    full_cfg,
    robot_client: RobotClient | None = None,
):
    save_chat_dir = os.path.join(chat_log_directory, f"task_{task_id}")
    os.makedirs(save_chat_dir, exist_ok=True)

    error_count = 0
    failed_steps = []

    graphs_str = graph_to_prompt_text_format(pred_initial_sg, title="Initial Graph")
    graphs_str += graph_to_prompt_text_format(pred_goal_sg, title="Final Graph")
    validation_goal_sg = gt_goal_sg or pred_goal_sg

    prompt = prompt.replace("<GRAPHS_HERE>", graphs_str)
    prompt = prompt.replace("<NUM_STEPS_HERE>", str(full_cfg.task.num_steps_per_call))

    check_parent_ready = not is_stacking
    check_final_graph = not is_stacking

    planner = SimplePlanChecker(
        initial_sg=pred_initial_sg,
        goal_sg=validation_goal_sg,
        run_on=pred_initial_sg,
        check_parent_ready=check_parent_ready,
        compare_final_solution=check_final_graph,
    )
    result_parser = partial(get_action_sequence, cfg=full_cfg)

    if full_cfg.models.api == "google":
        from verigraph.utils.gemini_chat_client import GeminiChatClient

        client = GeminiChatClient(result_parser=result_parser)
    elif full_cfg.models.api == "ollama":
        from verigraph.utils.ollama_chat_client import OllamaChatClient

        client = OllamaChatClient(
            model_name=full_cfg.models.llm_model,
            result_parser=result_parser,
        )
    else:
        from verigraph.utils.chat_client import OpenAIChatClient

        api_key = os.environ.get("OPENAI_API_KEY")
        client = OpenAIChatClient(
            full_cfg.models.llm_model, api_key=api_key, result_parser=result_parser
        )

    iteration_idx = 0
    save_path = os.path.join(save_chat_dir, f"iteration_{iteration_idx}.md")
    steps, end, log_path = client.begin_chat(prompt, save_path=save_path)

    current_graph = None
    executed_so_far: list[str] = []
    while error_count < full_cfg.task.error_threshold:
        prev_executed_count = len(executed_so_far)
        executed, step_failed, reason, current_graph, executed_so_far = (
            planner.execute_steps(steps)
        )
        newly_verified_actions = executed_so_far[prev_executed_count:]

        if robot_client is not None and newly_verified_actions:
            execute_plan_actions(
                newly_verified_actions,
                robot_client=robot_client,
                max_retries=full_cfg.execution.max_retries,
            )

        if not executed:
            failed_steps.append((step_failed, reason.name if reason else None))
            error_count += 1
        else:
            error_count = 0

        if end:
            break

        current_relations = get_graph_relations(current_graph)
        goal_relations = get_graph_relations(pred_goal_sg)

        feedback = {
            "goal_graph_relations": goal_relations,
            "current_graph_relations": current_relations,
            "last_provided_steps": steps,
            "failed_at_step": step_failed,
            "failure_reason": reason.name if reason else None,
            "executed_so_far": executed_so_far,
        }
        feedback_str = json.dumps(feedback, indent=4)

        with open(f"{log_path}-feedback.json", "w") as f:
            f.write(feedback_str)

        iteration_idx += 1
        save_path = os.path.join(save_chat_dir, f"{iteration_idx}.md")
        steps, end, log_path = client.continue_chat(feedback_str, save_path=save_path)

    if save_chat_dir:
        client.save_chat(os.path.join(save_chat_dir, "full.md"))
    solution_valid, fail_reason = planner.compare_executed_steps(is_stacking)
    valid_on_pred_goal, _ = planner.compare_executed_steps(
        is_stacking, alternate_goal=pred_goal_sg
    )

    final_graph = planner.get_current_state()

    f1_scores = ["N/A", "N/A"]
    goal_graph_accurate = "N/A"
    if gt_goal_sg is not None:
        f1_scores = get_graph_f1_score(gt_goal_sg, final_graph)
        goal_graph_accurate = is_matching_graphs(gt_goal_sg, pred_goal_sg)

    return {
        "valid_solution": solution_valid,
        "valid_on_pred_goal": valid_on_pred_goal,
        "f1_score_nodes": f1_scores[0],
        "f1_score_edges": f1_scores[1],
        "successful_executions": executed_so_far,
        "fail_reason": fail_reason.name if fail_reason else None,
        "failed_steps": failed_steps,
        "initial_graph_accurate": is_matching_graphs(gt_initial_sg, pred_initial_sg),
        "goal_graph_accurate": goal_graph_accurate,
    }, final_graph


def run_tasks(cfg):
    LOGGER.info("Running iterative planning with config:\n%s", pprint.pformat(cfg))

    paths = cfg.paths
    task_cfg = cfg.task
    visualization = cfg.visualization

    ensure_graph_plotting_available(visualization.plot_graph_images)

    task_name = task_cfg.task_name
    gt_sg_json = read_file_content(paths.gt_sg_path, is_json=True)
    cached_sg_path = paths.cached_predicted_sg_path
    cached_initial_sg_json = (
        read_file_content(cached_sg_path, is_json=True)
        if os.path.exists(cached_sg_path)
        else {}
    )
    if not cached_initial_sg_json:
        LOGGER.info(
            "No cached predicted scene graphs found at %s. Initial scene graphs "
            "will be generated on demand.",
            cached_sg_path,
        )
    global_objects = read_file_content(paths.global_objects_path)

    prompt = read_file_content(paths.iterative_plan_prompt)
    sg_lang_pair_sgg_prompt = read_file_content(paths.sg_instruction_pair_prompt)
    single_img_sg_prompt = read_file_content(paths.single_img_sg_prompt)

    root_img_dir = paths.scenes_dir

    current_datetime = datetime.datetime.now().strftime("%m-%d--%H-%M")
    log_directory = os.path.join(
        paths.base_log_dir, "planning_iterative", task_name, current_datetime
    )
    chat_log_directory = os.path.join(log_directory, "chat")
    sg_log_directory = os.path.join(log_directory, "scene_graphs")
    plan_log_directory = os.path.join(log_directory, "plans")

    os.makedirs(log_directory, exist_ok=True)
    os.makedirs(chat_log_directory, exist_ok=True)
    os.makedirs(plan_log_directory, exist_ok=True)
    if visualization.plot_graph_images:
        os.makedirs(sg_log_directory, exist_ok=True)

    tasks = get_tasks(cfg)
    task_runner = (
        run_task_iterative if task_cfg.method == "iterative" else run_task_single_shot
    )

    results = []
    for task in tqdm(tasks):
        img_key = task["initial"]
        img_path = get_scene_image_path(root_img_dir, img_key)
        task_id = task["id"]
        gt_available = task.get("gt_available", "goal" in task)

        try:
            robot_client = None
            if cfg.execution.online:
                robot_client = RobotClient(
                    server_address=cfg.execution.robot_server_address,
                    timeout_ms=cfg.execution.timeout_ms,
                )

            goal_img_path = None
            instruction = task["instruction"]
            gt_initial_sg = json_to_graph(gt_sg_json[img_key])
            is_stacking = task["task_type"] == "stacking" or task_name == "stacking"

            gt_available = False if is_stacking else gt_available
            gt_goal_sg = (
                None if not gt_available else json_to_graph(gt_sg_json[task["goal"]])
            )

            if task_name == "rearrange" or task_name == "kitchen_match":
                goal_key = task["goal"]
                gt_goal_sg = json_to_graph(gt_sg_json[goal_key])
                goal_img_path = get_scene_image_path(root_img_dir, goal_key)

                pred_initial_sg = predict_scene_graph(
                    img_path, global_objects, cfg, single_img_sg_prompt
                )
                pred_goal_sg = predict_scene_graph(
                    goal_img_path, global_objects, cfg, single_img_sg_prompt
                )
            else:
                if img_key in cached_initial_sg_json:
                    LOGGER.info("Using cached initial scene graph for %s", img_key)
                    pred_initial_sg = json_to_graph(cached_initial_sg_json[img_key])
                else:
                    pred_initial_sg = predict_scene_graph(
                        img_path, global_objects, cfg, single_img_sg_prompt
                    )

                graphs_str = graph_to_prompt_text_format(pred_initial_sg)
                pred_goal_sg = get_llm_result_for_prompt(
                    model=cfg.models.llm_model,
                    result_parser=text_to_single_graph,
                    prompt=sg_lang_pair_sgg_prompt,
                    placeholders=[
                        "<INITIAL_SG_HERE>",
                        "<INSTRUCTION_HERE>",
                    ],
                    replacements=[graphs_str, instruction],
                    save_chat_history_path=os.path.join(
                        chat_log_directory, f"{task_id}", f"{task_id}-sg-goal.md"
                    ),
                    api=cfg.models.api,
                )

            result, final_graph = task_runner(
                prompt=prompt,
                pred_initial_sg=pred_initial_sg,
                pred_goal_sg=pred_goal_sg,
                is_stacking=is_stacking,
                gt_initial_sg=gt_initial_sg,
                gt_goal_sg=gt_goal_sg,
                task_id=task_id,
                chat_log_directory=chat_log_directory,
                full_cfg=cfg,
                robot_client=robot_client,
            )

            if result["valid_solution"]:
                successful_actions = result.get(
                    "successful_executions", result.get("steps")
                )
                save_successful_plan(
                    successful_actions,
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
            raise
        except Exception:
            LOGGER.exception("Failed to execute task id %s.", task_id)
            raise
        finally:
            if robot_client is not None:
                robot_client.close()

    difficulty = task_cfg.difficulty or "all"
    results_json_path = os.path.join(log_directory, f"results_{difficulty}.json")
    process_results(results, output_path=results_json_path)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    run_tasks(cfg)


if __name__ == "__main__":
    main()
