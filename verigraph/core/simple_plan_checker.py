"""Constraint-based validation of high-level plans against scene graphs."""

import re

import networkx as nx

from verigraph.core.failure_code import FailureCode

COMMAND_PATTERN = re.compile(r"(\w+)\(([^)]*)\)")
SINGLE_ARGUMENT_ACTIONS = {"open", "close"}


class SimplePlanChecker:
    """Validate high-level plans against scene-graph constraints."""

    def __init__(
        self,
        initial_sg: nx.DiGraph,
        goal_sg: nx.DiGraph | None,
        run_on: nx.DiGraph,
        check_parent_ready: bool = False,
        compare_final_solution: bool = False,
    ) -> None:
        self.initial_sg = initial_sg
        self.goal_sg = goal_sg
        self.run_on = run_on
        self.current = self.run_on.copy()
        self.check_parent_ready = check_parent_ready
        self.compare_final_solution = compare_final_solution
        self.executed_so_far: list[str] = []

    def can_move(
        self, node: str, src: str | None, dst: str | None
    ) -> tuple[bool, FailureCode | None]:
        if not self.current.has_node(node):
            return (False, FailureCode.NO_MATCHING_NODE)

        if src is not None and not self.current.has_edge(src, node):
            return (False, FailureCode.NO_MATCHING_EDGE)

        # Can't be  moved if it still has children
        if len(list(self.current.successors(node))) > 0:
            return (False, FailureCode.STILL_HAS_CHILDREN)

        if dst not in self.current.nodes():
            return (False, FailureCode.NO_MATCHING_PARENT)

        if self.check_parent_ready and self.goal_sg is not None:
            current_parent = next(iter(self.current.predecessors(dst)), None)
            expected_parent = next(iter(self.goal_sg.predecessors(dst)), None)
            if current_parent != expected_parent:
                return (False, FailureCode.PARENT_NOT_READY)

        return (True, None)

    def perform_action(
        self,
        action: str,
        node: str,
        src: str | None = None,
        dst: str | None = None,
    ) -> tuple[bool, FailureCode | None]:
        action = action.lower()
        if action == "move":
            action_possible, reason = self.can_move(node, src, dst)
        elif action in SINGLE_ARGUMENT_ACTIONS:
            action_possible, reason = True, None
        else:
            return False, FailureCode.UNSUPPORTED_ACTION

        if not action_possible:
            return (action_possible, reason)

        if action == "move":
            if src is not None:
                self.current.remove_edge(src, node)

            if not self.has_property(dst, "can_contain", self.current):
                self.current.add_edge(dst, node, label="on")
            else:
                # assumption
                if dst is not None:
                    self.current.add_edge(dst, node, label="in")

        return (True, None)

    def is_valid_plan(
        self,
        steps: list[str],
        is_stacking: bool = False,
        alternate_goal: nx.DiGraph | None = None,
    ) -> tuple[bool, str | None, FailureCode | None]:
        self.current = self.run_on.copy()
        self.executed_so_far = []

        for step in steps:
            action, params, failure_code = self.parse_plan_step(step)
            if failure_code is not None:
                return False, step, failure_code

            executed, reason = self.perform_action(
                action, params[0], params[1], params[2]
            )
            if not executed:
                return False, step, reason

        if self.compare_final_solution:
            goal_graph = alternate_goal or self.goal_sg
            if goal_graph is None:
                raise ValueError(
                    "compare_final_solution=True requires a goal scene graph."
                )

            current_edges = set(self.current.edges())
            expected_edges = set(goal_graph.edges())

            current_nodes = set(self.current.nodes())
            expected_nodes = set(goal_graph.nodes())

            if current_nodes != expected_nodes:
                return (False, None, FailureCode.FINAL_GRAPH_NO_MATCHING_NODE)

            if current_edges != expected_edges:
                return (False, None, FailureCode.FINAL_GRAPH_DIFFERENT_EDGES)

        if is_stacking:
            valid, reason_code = self.is_valid_single_stack(self.current)
            return valid, None, reason_code

        return (True, None, None)

    def execute_steps(
        self, steps: list[str]
    ) -> tuple[bool, str | None, FailureCode | None, nx.DiGraph, list[str]]:
        for step in steps:
            action, params, failure_code = self.parse_plan_step(step)
            if failure_code is not None:
                return False, step, failure_code, self.current, self.executed_so_far

            executed, reason = self.perform_action(
                action, params[0], params[1], params[2]
            )
            if not executed:
                return False, step, reason, self.current, self.executed_so_far
            else:
                self.executed_so_far.append(step)

        return True, None, None, self.current, self.executed_so_far

    def compare_executed_steps(
        self,
        is_stacking: bool = False,
        alternate_goal: nx.DiGraph | None = None,
    ) -> tuple[bool, FailureCode | None]:
        if is_stacking:
            return self.is_valid_single_stack(self.current)

        goal_graph = alternate_goal or self.goal_sg
        if goal_graph is None:
            raise ValueError(
                "A goal scene graph is required to compare executed steps."
            )

        current_edges = set(self.current.edges())
        expected_edges = set(goal_graph.edges())

        current_nodes = set(self.current.nodes())
        expected_nodes = set(goal_graph.nodes())

        if current_nodes != expected_nodes:
            return (False, FailureCode.FINAL_GRAPH_NO_MATCHING_NODE)

        if current_edges != expected_edges:
            return (False, FailureCode.FINAL_GRAPH_DIFFERENT_EDGES)

        return (True, None)

    def get_current_state(self) -> nx.DiGraph:
        """Return a copy of the checker state after the most recent validation."""
        return self.current.copy()

    @staticmethod
    def is_valid_single_stack(graph: nx.DiGraph) -> tuple[bool, FailureCode | None]:
        n_leaf_nodes = 0
        for node in graph.nodes():
            successors = list(graph.successors(node))
            if len(successors) > 1:
                return False, FailureCode.STACKING_MULTIPLE_CHILDREN
            if graph.out_degree(node) == 0:
                n_leaf_nodes += 1

            if n_leaf_nodes > 1:
                return False, FailureCode.STACKING_MULTIPLE_LEAF_NODES

        return True, None

    @staticmethod
    def extract_action_and_params(text: str) -> tuple[str, list[str | None]]:
        match = COMMAND_PATTERN.search(text)
        if match is None:
            raise ValueError(
                "Invalid command format. Expected Command(param_1, ..., param_n)."
            )

        action = match.group(1)
        raw_params = match.group(2).strip()
        parameters = (
            [
                SimplePlanChecker.normalize_parameter(param)
                for param in raw_params.split(",")
            ]
            if raw_params
            else []
        )
        while len(parameters) < 3:
            parameters.append(None)
        return action, parameters

    @staticmethod
    def normalize_parameter(param: str) -> str | None:
        """Normalize a planner argument while preserving explicit ``None`` values."""
        value = param.strip().lower()
        return None if value in {"", "none", "null"} else value

    @staticmethod
    def parse_plan_step(
        text: str,
    ) -> tuple[str, list[str | None], FailureCode | None]:
        """Parse and validate one high-level planner action."""
        try:
            action, params = SimplePlanChecker.extract_action_and_params(text)
        except ValueError:
            return "", [None, None, None], FailureCode.INVALID_NUMBER_OF_ARGUMENTS

        action = action.lower()
        if action == "move":
            has_required_args = params[0] is not None and params[2] is not None
            if not has_required_args:
                return action, params, FailureCode.INVALID_NUMBER_OF_ARGUMENTS
        if action in SINGLE_ARGUMENT_ACTIONS:
            has_required_args = (
                params[0] is not None and params[1] is None and params[2] is None
            )
            if not has_required_args:
                return action, params, FailureCode.INVALID_NUMBER_OF_ARGUMENTS
        if action != "move" and action not in SINGLE_ARGUMENT_ACTIONS:
            return action, params, FailureCode.UNSUPPORTED_ACTION

        return action, params, None

    @staticmethod
    def has_property(
        node: str | None, property_name: str, graph: nx.DiGraph, value=None
    ) -> bool:
        if node not in graph.nodes():
            return False

        properties = graph.nodes[node]
        if value is not None:
            return properties.get(property_name, None) == value

        return property_name in properties
