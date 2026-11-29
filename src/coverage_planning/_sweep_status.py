"""AVL sweep status with ranks for pairing consecutive boundary edges."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .decomposition import _Edge, _Section


@dataclass(eq=False, slots=True)
class _Node:
    edge: _Edge
    parent: _Node | None = None
    left: _Node | None = None
    right: _Node | None = None
    height: int = 1
    size: int = 1

    def refresh(self) -> None:
        self.height = 1 + max(_height(self.left), _height(self.right))
        self.size = 1 + _size(self.left) + _size(self.right)

    def balance(self) -> int:
        return _height(self.left) - _height(self.right)


def _height(node: _Node | None) -> int:
    return node.height if node else 0


def _size(node: _Node | None) -> int:
    return node.size if node else 0


class _ActiveEdges:
    def __init__(self) -> None:
        self._root: _Node | None = None
        self._nodes: dict[_Edge, _Node] = {}

    def __len__(self) -> int:
        return _size(self._root)

    def insert(self, edge: _Edge, x: float) -> None:
        new = _Node(edge)
        self._nodes[edge] = new
        if self._root is None:
            self._root = new
            return

        order = edge.right_order(x)
        node = self._root
        while True:
            # Continuing edges keep their order. Outgoing slopes resolve ties
            # at a vertex without sampling between consecutive events.
            goes_left = order < node.edge.right_order(x)
            child = node.left if goes_left else node.right
            if child is None:
                if goes_left:
                    node.left = new
                else:
                    node.right = new
                new.parent = node
                self._rebalance(node)
                return
            node = child

    def remove(self, edge: _Edge) -> None:
        # Use the node handle because order at the event differs on its two sides.
        node = self._nodes.pop(edge)
        if node.left and node.right:
            successor = node.right
            while successor.left:
                successor = successor.left
            node.edge = successor.edge
            self._nodes[node.edge] = node
            node = successor
        parent = node.parent
        self._replace(parent, node, node.left or node.right)
        self._rebalance(parent)

    def sections(self, x: float, bands: list[tuple[float, float]]) -> list[_Section]:
        """Visit only edge pairs containing or touching an event band."""
        sections: list[_Section] = []
        stop = 0
        for low, high in bands:
            # Expand to whole floor/ceiling pairs. The odd rank case includes
            # a section that spans the band even when neither edge hits it.
            start = max(stop, self._rank(x, low, inclusive=False) // 2 * 2)
            stop = (self._rank(x, high, inclusive=True) + 1) // 2 * 2
            if start < stop:
                edges = self._edges(self._root, start, stop)
                sections.extend(zip(edges, edges, strict=True))
        return sections

    def _rank(self, x: float, y: float, *, inclusive: bool) -> int:
        """Count edges below y, optionally including edges at y."""
        rank = 0
        node = self._root
        while node:
            height = node.edge.height(x)
            if height < y or (inclusive and height == y):
                rank += _size(node.left) + 1
                node = node.right
            else:
                node = node.left
        return rank

    def _edges(self, node: _Node | None, start: int, stop: int) -> Iterator[_Edge]:
        if node is None:
            return
        index = _size(node.left)
        if start < index:
            yield from self._edges(node.left, start, min(stop, index))
        if start <= index < stop:
            yield node.edge
        if index + 1 < stop:
            yield from self._edges(node.right, max(0, start - index - 1), stop - index - 1)

    def _replace(self, parent: _Node | None, old: _Node, new: _Node | None) -> None:
        if parent is None:
            self._root = new
        elif parent.left is old:
            parent.left = new
        else:
            parent.right = new
        if new:
            new.parent = parent

    def _rotate_left(self, node: _Node) -> _Node:
        pivot = node.right
        assert pivot is not None
        self._replace(node.parent, node, pivot)
        node.right = pivot.left
        if node.right:
            node.right.parent = node
        pivot.left = node
        node.parent = pivot
        node.refresh()
        pivot.refresh()
        return pivot

    def _rotate_right(self, node: _Node) -> _Node:
        pivot = node.left
        assert pivot is not None
        self._replace(node.parent, node, pivot)
        node.left = pivot.right
        if node.left:
            node.left.parent = node
        pivot.right = node
        node.parent = pivot
        node.refresh()
        pivot.refresh()
        return pivot

    def _rebalance(self, node: _Node | None) -> None:
        while node:
            node.refresh()
            balance = node.balance()
            if balance > 1:
                assert node.left is not None
                if node.left.balance() < 0:
                    self._rotate_left(node.left)
                node = self._rotate_right(node)
            elif balance < -1:
                assert node.right is not None
                if node.right.balance() > 0:
                    self._rotate_right(node.right)
                node = self._rotate_left(node)
            node = node.parent
