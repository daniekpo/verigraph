"""Utilities for loading and executing verified robot plans."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

from verigraph.utils.robot_client import RobotClient

LOGGER = logging.getLogger(__name__)

PLAN_STEP_PATTERN = re.compile(r"^\s*([a-zA-Z_]\w*)\s*\((.*?)\)\s*$")


def parse_plan_step(step: str) -> tuple[str, list[str]]:
    """Parse a plan step like ``move(block, table, stack)``.

    Args:
        step: Action string from a verified plan.

    Returns:
        Tuple of action name and stripped string parameters.

    Raises:
        ValueError: If the step is not in ``name(arg1, arg2, ...)`` form.
    """
    match = PLAN_STEP_PATTERN.match(step)
    if match is None:
        raise ValueError(
            f"Invalid plan step format: {step!r}. "
            "Expected syntax like move(object, source, destination)."
        )

    action = match.group(1).lower()
    params_str = match.group(2).strip()
    if not params_str:
        return action, []

    params = [param.strip().lower() for param in params_str.split(",")]
    return action, params


def get_robot_command(step: str) -> tuple[str, str, str]:
    """Convert a verified plan step into robot pick-and-place arguments.

    Args:
        step: Verified plan step.

    Returns:
        Tuple of target object, destination object, and relationship.

    Raises:
        ValueError: If the step cannot be executed by the released robot client.
    """
    action, params = parse_plan_step(step)
    if action != "move":
        raise ValueError(
            f"Unsupported robot action {action!r} in step {step!r}. "
            "The released robot executor only supports move(...) actions."
        )

    if len(params) != 3:
        raise ValueError(
            f"Expected move(...) to have three arguments in step {step!r}, "
            f"got {len(params)}."
        )

    target_obj = params[0].replace("_", " ")
    destination_obj = params[2].replace("_", " ")
    return target_obj, destination_obj, "on"


def save_successful_plan(actions: list[str], output_path: str) -> None:
    """Write one verified action per line."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text("\n".join(actions) + ("\n" if actions else ""))


def _resolve_results_entry(
    plan_data: dict, task_id: int | str | None
) -> tuple[dict, str | None]:
    if task_id is not None:
        task_key = str(task_id)
        if task_key not in plan_data:
            raise ValueError(
                f"Task id {task_id!r} not found in plan artifact. "
                f"Available task ids: {[k for k in plan_data if k != 'summary']}"
            )
        return plan_data[task_key], task_key

    candidate_keys = [key for key in plan_data if key != "summary"]
    if len(candidate_keys) != 1:
        raise ValueError(
            "Multiple task entries found in plan artifact. "
            "Pass execution.task_id to choose which plan to execute."
        )

    task_key = candidate_keys[0]
    return plan_data[task_key], task_key


def load_plan_actions(
    plan_path: str, task_id: int | str | None = None
) -> tuple[list[str], str | None]:
    """Load verified actions from a saved plan artifact.

    Supported inputs:
    - `results.json` produced by planning scripts
    - plain text files with one action per line

    Args:
        plan_path: Path to a saved plan artifact.
        task_id: Optional task id when the JSON artifact contains multiple tasks.

    Returns:
        Tuple of loaded actions and the resolved task id when available.
    """
    path = Path(plan_path)
    if not path.exists():
        raise FileNotFoundError(f"Plan artifact not found: {plan_path}")

    if path.suffix.lower() == ".json":
        plan_data = json.loads(path.read_text())
        if not isinstance(plan_data, dict):
            raise ValueError(
                f"Expected a JSON object in {plan_path}, got {type(plan_data).__name__}."
            )

        entry, resolved_task_id = _resolve_results_entry(plan_data, task_id)
        if not isinstance(entry, dict):
            raise ValueError(
                f"Expected task entry {resolved_task_id!r} to be a JSON object."
            )

        if not entry.get("valid_solution", False):
            raise ValueError(
                f"Task {resolved_task_id!r} is not marked as a valid solution in "
                f"{plan_path}. Refusing to execute an unverified plan."
            )

        actions = entry.get("successful_executions")
        if actions is None:
            actions = entry.get("steps")

        if not isinstance(actions, list) or not all(
            isinstance(action, str) for action in actions
        ):
            raise ValueError(
                f"Could not find a valid action list for task {resolved_task_id!r} "
                f"in {plan_path}."
            )

        return actions, resolved_task_id

    actions = [
        line.strip()
        for line in path.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not actions:
        raise ValueError(f"No actions found in plan artifact: {plan_path}")

    return actions, None


def execute_plan_actions(
    actions: list[str],
    robot_client: RobotClient,
    start_at_idx: int = 0,
    max_retries: int = 0,
) -> list[str]:
    """Execute verified actions on the robot server.

    Args:
        actions: Verified action strings.
        robot_client: Live robot client.
        start_at_idx: Number of verified actions to skip before execution.
        max_retries: Retries per action after a runtime failure.

    Returns:
        The subset of actions successfully executed during this call.
    """
    executed_actions: list[str] = []

    for idx, action in enumerate(actions):
        if idx < start_at_idx:
            LOGGER.info("Skipping action %s because it is before start_at_idx", action)
            continue

        target_obj, destination_obj, relationship = get_robot_command(action)
        LOGGER.info(
            "Executing verified action %s: place %s %s %s",
            idx,
            target_obj,
            relationship,
            destination_obj,
        )

        retries = 0
        while True:
            try:
                _ = robot_client.pick_and_place(
                    target_obj=target_obj,
                    dest_obj=destination_obj,
                    relationship=relationship,
                )
                executed_actions.append(action)
                break
            except RuntimeError:
                retries += 1
                if retries > max_retries:
                    raise

                LOGGER.warning(
                    "Robot action failed for %s. Retrying (%s/%s).",
                    action,
                    retries,
                    max_retries,
                )
                try:
                    _ = robot_client.go_home()
                except RuntimeError:
                    LOGGER.warning("Robot go_home() failed during retry recovery.")

    return executed_actions
