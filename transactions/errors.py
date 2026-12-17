"""Exceptions raised by the M4 transaction and recovery subsystem."""


class TransactionError(Exception):
    """Base class for transaction subsystem failures."""


class TransactionAbortedError(TransactionError):
    """The transaction is no longer active and cannot run statements."""


class SerializationFailure(TransactionError):
    """The transaction was aborted to preserve the requested isolation level."""


class DeadlockError(TransactionError):
    """The lock manager selected this transaction as a deadlock victim."""


class LockTimeoutError(TransactionError):
    """A lock request waited longer than its configured timeout."""


class RowTooLargeError(TransactionError):
    """A row's version chain no longer fits in its page."""


class RecoveryError(TransactionError):
    """The write-ahead log is inconsistent and recovery cannot continue."""


class SimulatedCrash(TransactionError):
    """Raised by test-only recovery fault hooks to emulate a process crash."""
