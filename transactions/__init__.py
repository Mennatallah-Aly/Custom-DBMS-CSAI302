"""M4 transaction and recovery subsystem.

Main exports::

    from transactions import Database, IsolationLevel
    from transactions.errors import (
        DeadlockError, SerializationFailure, TransactionAbortedError,
    )
"""

from .engine import Database, Transaction
from .errors import (
    DeadlockError,
    LockTimeoutError,
    RecoveryError,
    RowTooLargeError,
    SerializationFailure,
    SimulatedCrash,
    TransactionAbortedError,
    TransactionError,
)
from .isolation import IsolationLevel
from .lock_manager import LockManager, LockMode

__all__ = [
    "Database",
    "Transaction",
    "IsolationLevel",
    "LockManager",
    "LockMode",
    "DeadlockError",
    "LockTimeoutError",
    "RecoveryError",
    "RowTooLargeError",
    "SerializationFailure",
    "SimulatedCrash",
    "TransactionAbortedError",
    "TransactionError",
]
