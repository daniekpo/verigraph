"""Execute a verified saved plan on a robot server."""

from __future__ import annotations

import datetime
import logging
import os

import hydra

from verigraph.utils.plan_execution import (
    execute_plan_actions,
    load_plan_actions,
    save_successful_plan,
)
from verigraph.utils.robot_client import RobotClient


LOGGER = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../config", config_name="config")
def main(cfg) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    execution = cfg.execution
    if not execution.plan_path:
        raise ValueError(
            "execution.plan_path must point to a saved results.json or "
            "successful_plan.txt artifact."
        )

    actions, resolved_task_id = load_plan_actions(
        execution.plan_path,
        execution.task_id,
    )
    task_label = resolved_task_id or "plan"

    timestamp = datetime.datetime.now().strftime("%m-%d--%H-%M-%S")
    log_directory = os.path.join("logs", "execution", str(task_label), timestamp)
    os.makedirs(log_directory, exist_ok=True)

    LOGGER.info(
        "Loaded %s verified actions from %s",
        len(actions),
        execution.plan_path,
    )

    with RobotClient(
        server_address=execution.robot_server_address,
        timeout_ms=execution.timeout_ms,
    ) as robot_client:
        executed_actions = execute_plan_actions(
            actions,
            robot_client=robot_client,
            start_at_idx=execution.start_at_idx,
            max_retries=execution.max_retries,
        )

    save_successful_plan(
        executed_actions,
        os.path.join(log_directory, "executed_actions.txt"),
    )
    LOGGER.info(
        "Executed %s actions. Log saved to %s", len(executed_actions), log_directory
    )


if __name__ == "__main__":
    main()
