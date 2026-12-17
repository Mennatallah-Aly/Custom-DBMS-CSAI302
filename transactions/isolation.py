"""Isolation levels supported by the MVCC transaction manager."""

from enum import Enum


class IsolationLevel(str, Enum):
    READ_UNCOMMITTED = "READ UNCOMMITTED"
    READ_COMMITTED = "READ COMMITTED"
    REPEATABLE_READ = "REPEATABLE READ"
    SERIALIZABLE = "SERIALIZABLE"

    @classmethod
    def parse(cls, value: "IsolationLevel | str | None") -> "IsolationLevel":
        if value is None:
            return cls.SERIALIZABLE
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError("Isolation level must be an IsolationLevel or a string")
        key = "_".join(value.strip().upper().replace("-", " ").split())
        aliases = {
            "READ_UNCOMMITTED": cls.READ_UNCOMMITTED,
            "RU": cls.READ_UNCOMMITTED,
            "READ_COMMITTED": cls.READ_COMMITTED,
            "RC": cls.READ_COMMITTED,
            "REPEATABLE_READ": cls.REPEATABLE_READ,
            "RR": cls.REPEATABLE_READ,
            "SNAPSHOT": cls.REPEATABLE_READ,
            "SERIALIZABLE": cls.SERIALIZABLE,
            "SER": cls.SERIALIZABLE,
        }
        try:
            return aliases[key]
        except KeyError:
            raise ValueError(f"Unsupported isolation level: {value!r}") from None

    @property
    def uses_fixed_snapshot(self) -> bool:
        """REPEATABLE READ and SERIALIZABLE keep one snapshot for the transaction."""
        return self in (IsolationLevel.REPEATABLE_READ, IsolationLevel.SERIALIZABLE)

    @property
    def sees_uncommitted(self) -> bool:
        return self is IsolationLevel.READ_UNCOMMITTED

    @property
    def validates_read_set(self) -> bool:
        """SERIALIZABLE adds commit-time validation that prevents write skew."""
        return self is IsolationLevel.SERIALIZABLE
