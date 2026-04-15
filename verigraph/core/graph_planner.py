import networkx as nx

from verigraph.core.failure_code import FailureCode
from verigraph.utils.common import get_edge_dict


class GraphPlanner:
    """Transform an initial scene graph into a goal graph via move operations."""

    def __init__(self, initial: nx.DiGraph, goal: nx.DiGraph) -> None:
        self.initial = initial
        self.goal = goal
        self.current = initial.copy()

    def get_current_state(self) -> dict:
        """Returns a dictionary describing edges in the current graph. This can
        be helpful to see the current transformation state to know what edge to
        move next.

        Returns:
            dict: a dictionary of the graph edges
        """
        return get_edge_dict(self.current)

    def can_move(self, node, dst) -> tuple[bool, FailureCode | None]:
        """Check whether ``node`` can be moved to ``dst`` in the current graph."""
        if not self.current.has_node(node):
            return (False, FailureCode.NO_MATCHING_NODE)

        # Can't be  moved if it still has children
        if len(list(self.current.successors(node))) > 0:
            return (False, FailureCode.STILL_HAS_CHILDREN)

        # check if dst exists in current graph and if it's in its final location
        if dst not in self.current.nodes():
            return (False, FailureCode.NO_MATCHING_PARENT)

        cur_dest_parent = list(self.current.predecessors(dst))
        expected_dest_parent = list(self.goal.predecessors(dst))

        cur_dest_parent = next(iter(cur_dest_parent), None)
        expected_dest_parent = next(iter(expected_dest_parent), None)

        if cur_dest_parent != expected_dest_parent:
            return (False, FailureCode.PARENT_NOT_READY)

        return (True, None)

    def move(self, node, src, dst) -> tuple[bool, FailureCode | None]:
        """Apply a move operation in the working graph."""
        if src is not None and not self.current.has_edge(src, node):
            return (False, FailureCode.NO_MATCHING_EDGE)

        possible, reason = self.can_move(node, dst)
        if not possible:
            return (False, reason)

        if src is not None:
            self.current.remove_edge(src, node)
        self.current.add_edge(dst, node)

        return (True, None)

    def is_valid_solution(
        self, steps: list[str]
    ) -> tuple[bool, str | None, FailureCode | None]:
        """Validate a move sequence against the initial and goal graphs."""
        temp = self.current.copy()
        self.current = self.initial.copy()
        try:
            for step in steps:
                if isinstance(step, list):
                    node, src, dst = [s.strip() for s in step]
                else:
                    node, src, dst = [s.strip() for s in step.split(",")]

                possible, reason = self.can_move(node, dst)
                if not possible:
                    return (False, step, reason)

                if src.lower() == "none":
                    src = None

                self.move(node, src, dst)

            current_edges = set(self.current.edges())
            final_edges = set(self.goal.edges())

            if current_edges != final_edges:
                return (False, None, FailureCode.FINAL_GRAPH_NOT_MATCH_GOAL)

            return (True, None, None)
        finally:
            self.current = temp
