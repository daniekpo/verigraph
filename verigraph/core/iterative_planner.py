"""Iterative plan validation against scene-graph constraints."""

import networkx as nx
import re

from verigraph.core.failure_code import FailureCode

COMMAND_PATTERN = re.compile(r"(\w+)\(([^)]*)\)")
SINGLE_ARGUMENT_ACTIONS = {"open", "close"}


class IterativePlanner:
    """Validate and execute multi-step plans against scene-graph constraints."""

    def __init__(
        self,
        initial: nx.DiGraph,
        goal: nx.DiGraph,
        check_parent_ready: bool = True,
        compare_final_solution: bool = True,
        run_steps_on: nx.DiGraph | None = None,
    ) -> None:
        self.initial = run_steps_on or initial
        self.goal = goal
        self.current = self.initial.copy()
        self.goal_nodes = set(self.goal.nodes())
        self.check_parent_ready = check_parent_ready
        self.compare_final_solution = compare_final_solution

    @staticmethod
    def has_property(
        node: str | None,
        property_name: str,
        graph: nx.DiGraph,
        value=None,
    ) -> bool:
        if node not in graph.nodes():
            return False

        properties = graph.nodes[node]
        if value is not None:
            return properties.get(property_name, None) == value

        return property_name in properties

    def can_move(
        self, node: str, src: str | None, dst: str | None
    ) -> tuple[bool, FailureCode | None]:
        if src is not None and not self.current.has_edge(src, node):
            return (False, FailureCode.NO_MATCHING_EDGE)

        if not self.current.has_node(node):
            return (False, FailureCode.NO_MATCHING_NODE)

        # Can't be  moved if it still has children
        if len(list(self.current.successors(node))) > 0:
            return (False, FailureCode.STILL_HAS_CHILDREN)

        # check if dst exists in current graph and if it's in its final location
        if dst not in self.current.nodes():
            return (False, FailureCode.NO_MATCHING_PARENT)

        if self.check_parent_ready:
            cur_dest_parent = list(self.current.predecessors(dst))
            expected_dest_parent = list(self.goal.predecessors(dst))

            cur_dest_parent = next(iter(cur_dest_parent), None)
            expected_dest_parent = next(iter(expected_dest_parent), None)

            if cur_dest_parent != expected_dest_parent:
                return (False, FailureCode.PARENT_NOT_READY)

        # check if src needs to be opened
        if src is not None and self.has_property(src, "can_contain", self.current):
            if self.has_property(
                src, "can_open", self.current
            ) and not self.has_property(src, "is_open", self.current, True):
                return (False, FailureCode.SRC_MUST_BE_OPEN)

        # check if dest needs to be opened
        if dst is not None and self.has_property(dst, "can_contain", self.current):
            if self.has_property(
                dst, "can_open", self.current
            ) and not self.has_property(dst, "is_open", self.current, True):
                return (False, FailureCode.DESTINATION_MUST_BE_OPEN)

        return (True, None)

    def can_open(self, node: str) -> tuple[bool, FailureCode | None]:
        if not self.has_property(node, "can_open", self.current):
            return (False, FailureCode.NOT_OPENABLE)

        if self.has_property(node, "is_open", self.current, True):
            return (False, FailureCode.ALREADY_OPEN)

        return (True, None)

    def can_close(self, node: str) -> tuple[bool, FailureCode | None]:
        if not self.has_property(node, "can_open", self.current):
            return (False, FailureCode.NOT_CLOSABLE)

        if self.has_property(node, "is_open", self.current, False):
            return (False, FailureCode.ALREADY_CLOSED)

        return (True, None)

    def can_perform_action(
        self, action: str, node: str, src: str | None = None, dst: str | None = None
    ) -> tuple[bool, FailureCode | None]:
        if action.lower() == "move":
            return self.can_move(node, src, dst)
        if action.lower() == "open":
            return self.can_open(node)
        if action.lower() == "close":
            return self.can_close(node)
        return False, FailureCode.UNSUPPORTED_ACTION

    def perform_action(
        self, action: str, node: str, src=None, dst=None
    ) -> tuple[bool, FailureCode | None]:
        action_possible, reason = self.can_perform_action(action, node, src, dst)
        if not action_possible:
            return (action_possible, reason)

        action = action.lower()
        if action == "move":
            if src is not None:
                self.current.remove_edge(src, node)

            if not self.has_property(dst, "can_contain", self.current):
                self.current.add_edge(dst, node, label="on")
            else:
                # move into
                if dst is not None:
                    self.current.add_edge(dst, node, label="in")

        if action == "open":
            self.current.nodes[node]["is_open"] = True
        if action == "close":
            self.current.nodes[node]["is_open"] = False

        return (True, None)

    def perform_operation(self, operation: str) -> tuple[bool, FailureCode | None]:
        try:
            command, params = self.extract_command_and_params(operation)
        except ValueError:
            return False, FailureCode.INVALID_NUMBER_OF_ARGUMENTS

        if command.lower() == "move":
            has_required_args = (
                len(params) == 3 and params[0] is not None and params[2] is not None
            )
            if not has_required_args:
                return False, FailureCode.INVALID_NUMBER_OF_ARGUMENTS
            executed, reason = self.perform_action(
                command, params[0], params[1], params[2]
            )
        elif command.lower() in SINGLE_ARGUMENT_ACTIONS:
            has_required_args = len(params) == 1 and params[0] is not None
            if not has_required_args:
                return False, FailureCode.INVALID_NUMBER_OF_ARGUMENTS
            executed, reason = self.perform_action(command, params[0])
        else:
            return False, FailureCode.UNSUPPORTED_ACTION

        return executed, reason

    def is_valid_solution(
        self, steps: list[str]
    ) -> tuple[bool, str | None, FailureCode | None]:
        temp = self.current.copy()
        self.current = self.initial.copy()
        try:
            for step in steps:
                try:
                    command, params = self.extract_command_and_params(step)
                except ValueError:
                    return (False, step, FailureCode.INVALID_NUMBER_OF_ARGUMENTS)

                if command.lower() == "move":
                    has_required_args = (
                        len(params) == 3
                        and params[0] is not None
                        and params[2] is not None
                    )
                    if not has_required_args:
                        return (False, step, FailureCode.INVALID_NUMBER_OF_ARGUMENTS)
                    executed, reason = self.perform_action(
                        command, params[0], params[1], params[2]
                    )
                elif command.lower() in SINGLE_ARGUMENT_ACTIONS:
                    has_required_args = len(params) == 1 and params[0] is not None
                    if not has_required_args:
                        return (False, step, FailureCode.INVALID_NUMBER_OF_ARGUMENTS)
                    executed, reason = self.perform_action(command, params[0])
                else:
                    return (False, step, FailureCode.UNSUPPORTED_ACTION)

                if not executed:
                    return (False, step, reason)

            if self.compare_final_solution:
                current_edges = set(self.current.edges())
                final_edges = set(self.goal.edges())

                if current_edges != final_edges:
                    return (False, None, FailureCode.FINAL_GRAPH_NOT_MATCH_GOAL)

                current_nodes = list(self.current.nodes(data=True))
                if len(current_nodes) != len(self.goal_nodes):
                    return (False, None, FailureCode.FINAL_GRAPH_NOT_MATCH_GOAL)

                for node, attr in current_nodes:
                    if node not in self.goal_nodes:
                        return (False, None, FailureCode.FINAL_GRAPH_NO_MATCHING_NODE)

                    if attr != self.goal.nodes[node]:
                        return (
                            False,
                            None,
                            FailureCode.FINAL_GRAPH_ERROR_PROPERTIES_DIFFERENT,
                        )

            return (True, None, None)
        finally:
            self.current = temp

    @staticmethod
    def extract_command_and_params(text: str) -> tuple[str, list[str | None]]:
        match = COMMAND_PATTERN.search(text)
        if match is None:
            raise ValueError(
                "Invalid command format. Expected Command(param_1, ..., param_n)."
            )

        function_name = match.group(1)
        raw_params = match.group(2).strip()
        parameters = (
            [
                IterativePlanner.normalize_parameter(param)
                for param in raw_params.split(",")
            ]
            if raw_params
            else []
        )
        return function_name, parameters

    @staticmethod
    def normalize_parameter(param: str) -> str | None:
        """Normalize a planner argument while preserving explicit ``None`` values."""
        value = param.strip().lower()
        return None if value in {"", "none", "null"} else value
