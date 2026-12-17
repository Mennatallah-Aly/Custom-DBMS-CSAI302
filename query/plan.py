"""Query execution plan representation and visualization."""

from dataclasses import dataclass


@dataclass
class QueryPlan:
    operation: str
    table: str | None = None
    details: str = ""
    estimated_cost: int = 0
    children: tuple = ()

    def to_dict(self) -> dict:
        return {
            "operation": self.operation,
            "table": self.table,
            "details": self.details,
            "estimated_cost": self.estimated_cost,
            "children": [
                child.to_dict() for child in self.children
            ],
        }

    def visualize(self) -> str:
        """Return a readable tree representation of the plan."""
        lines = []

        def visit(node, prefix="", is_last=True):
            connector = "└── " if is_last else "├── "

            label = node.operation

            if node.table:
                label += f" [{node.table}]"

            if node.details:
                label += f" - {node.details}"

            label += f" (cost={node.estimated_cost})"

            lines.append(prefix + connector + label)

            child_prefix = prefix + (
                "    " if is_last else "│   "
            )

            for index, child in enumerate(node.children):
                visit(
                    child,
                    child_prefix,
                    index == len(node.children) - 1,
                )

        visit(self)
        return "\n".join(lines)
