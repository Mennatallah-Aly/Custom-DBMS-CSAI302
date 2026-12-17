"""Strict two-phase row lock manager with wait-for-graph deadlock detection.

Shared/Exclusive locks are granted per hashable resource (the transaction
engine uses ``("row", table, row_id)``).  A transaction keeps every lock until
commit or abort.  When a request would block, the manager builds a wait-for
graph from waiting transactions to current holders, looks for a cycle, and
aborts the victim with the largest transaction ID (the youngest transaction).
All waiting threads use one condition variable, which keeps the small course
project implementation simple and easy to audit.
"""

import threading
import time
from enum import Enum
from typing import Hashable

from .errors import DeadlockError, LockTimeoutError


class LockMode(str, Enum):
    SHARED = "S"
    EXCLUSIVE = "X"


def _normalize_mode(mode: "LockMode | str") -> str:
    if isinstance(mode, LockMode):
        return mode.value
    if not isinstance(mode, str):
        raise TypeError("Lock mode must be 'S' or 'X'")
    key = mode.strip().upper()
    if key in ("S", "SHARED"):
        return "S"
    if key in ("X", "EXCLUSIVE"):
        return "X"
    raise ValueError(f"Unsupported lock mode: {mode!r}")


def _compatible(requested: str, held: str) -> bool:
    return requested == "S" and held == "S"


class LockManager:
    def __init__(self) -> None:
        self._condition = threading.Condition(threading.RLock())
        self._granted: dict[Hashable, dict[int, str]] = {}
        self._waiting: dict[int, tuple[Hashable, str]] = {}
        self._deadlocked: set[int] = set()

        self.acquisitions = 0
        self.waits = 0
        self.releases = 0
        self.deadlocks_detected = 0
        self.victims: list[int] = []

    def acquire(
        self,
        txid: int,
        resource: Hashable,
        mode: "LockMode | str" = LockMode.EXCLUSIVE,
        timeout: float | None = None,
    ) -> bool:
        wanted = _normalize_mode(mode)
        deadline = None if timeout is None else time.monotonic() + timeout

        with self._condition:
            while True:
                if txid in self._deadlocked:
                    self._waiting.pop(txid, None)
                    self._condition.notify_all()
                    raise DeadlockError(
                        f"Transaction {txid} was selected as a deadlock victim"
                    )

                if self._can_grant(txid, resource, wanted):
                    held = self._granted.setdefault(resource, {})
                    existing = held.get(txid)
                    # Re-requesting a weaker mode never downgrades an X lock.
                    held[txid] = "X" if existing == "X" or wanted == "X" else "S"
                    self._waiting.pop(txid, None)
                    self.acquisitions += 1
                    self._condition.notify_all()
                    return True

                if txid not in self._waiting:
                    self.waits += 1
                self._waiting[txid] = (resource, wanted)

                cycle = self._find_cycle()
                if cycle:
                    self.deadlocks_detected += 1
                    victim = max(cycle)
                    self._deadlocked.add(victim)
                    self.victims.append(victim)
                    # Remove the victim from the wait graph immediately so other
                    # waiters do not detect the same cycle repeatedly before the
                    # victim thread wakes up.
                    self._waiting.pop(victim, None)
                    self._condition.notify_all()
                    if victim == txid:
                        raise DeadlockError(
                            f"Transaction {txid} was selected as a deadlock victim "
                            f"while waiting for {resource!r}"
                        )
                    continue

                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        self._waiting.pop(txid, None)
                        self._condition.notify_all()
                        raise LockTimeoutError(
                            f"Timed out waiting for lock {wanted} on {resource!r}"
                        )
                    self._condition.wait(remaining)
                else:
                    self._condition.wait()

    def _can_grant(self, txid: int, resource: Hashable, wanted: str) -> bool:
        holders = self._granted.get(resource)
        if not holders:
            return True
        for holder, held_mode in holders.items():
            if holder == txid:
                continue
            if not _compatible(wanted, held_mode):
                return False
        return True

    def _wait_for_graph(self) -> dict[int, set[int]]:
        graph: dict[int, set[int]] = {}
        for waiter, (resource, wanted) in self._waiting.items():
            holders = self._granted.get(resource, {})
            edges = {
                holder
                for holder, held_mode in holders.items()
                if holder != waiter and not _compatible(wanted, held_mode)
            }
            if edges:
                graph.setdefault(waiter, set()).update(edges)
        return graph

    def wait_for_graph(self) -> dict[int, set[int]]:
        with self._condition:
            return self._wait_for_graph()

    def _find_cycle(self) -> list[int] | None:
        graph = self._wait_for_graph()
        state: dict[int, int] = {}  # 1 = visiting, 2 = done
        stack: list[int] = []

        def visit(node: int) -> list[int] | None:
            state[node] = 1
            stack.append(node)
            for nxt in sorted(graph.get(node, ())):
                if state.get(nxt) == 1:
                    start = stack.index(nxt)
                    return stack[start:]
                if state.get(nxt, 0) == 0:
                    found = visit(nxt)
                    if found:
                        return found
            stack.pop()
            state[node] = 2
            return None

        for node in sorted(graph):
            if state.get(node, 0) == 0:
                found = visit(node)
                if found:
                    return found
        return None

    def deadlock_cycle(self) -> list[int] | None:
        """Inspect the current wait-for graph without changing it."""
        with self._condition:
            return self._find_cycle()

    def release_all(self, txid: int) -> int:
        """Release every lock held by ``txid`` and wake waiters."""
        with self._condition:
            released = 0
            for resource in list(self._granted):
                holders = self._granted[resource]
                if txid in holders:
                    del holders[txid]
                    released += 1
                if not holders:
                    del self._granted[resource]
            self._waiting.pop(txid, None)
            self._deadlocked.discard(txid)
            self.releases += released
            self._condition.notify_all()
            return released

    def held_locks(self, txid: int) -> dict[Hashable, str]:
        with self._condition:
            return {
                resource: holders[txid]
                for resource, holders in self._granted.items()
                if txid in holders
            }

    def is_deadlocked(self, txid: int) -> bool:
        with self._condition:
            return txid in self._deadlocked

    def stats(self) -> dict:
        with self._condition:
            return {
                "acquisitions": self.acquisitions,
                "waits": self.waits,
                "releases": self.releases,
                "deadlocks_detected": self.deadlocks_detected,
                "victims": list(self.victims),
                "active_lock_resources": len(self._granted),
                "waiting_transactions": len(self._waiting),
            }
