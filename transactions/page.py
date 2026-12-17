"""A checksummed page-sized container for one row's MVCC version chain.

The ARIES implementation needs a page LSN stored on every data page so redo can
tell whether a log record has already been applied.  The M1 ``SlottedPage`` has
a different header, so M4 uses this small page type for transactional tables
and still stores it through the team's ``DiskManager`` and ``BufferPoolManager``.

Physics/design note: each page holds exactly one row's version chain.  Keeping
a row's versions together makes full-page redo and undo images safe: a victim
transaction restoring its before-image can never overwrite another row's
committed update, and the row-lock protocol guarantees no other transaction
can be writing that row at the same time.
"""

import struct

from .errors import RecoveryError

PAGE_SIZE = 4096


class RowPage:
    PAGE_SIZE = PAGE_SIZE
    MAGIC = b"TXPG"
    VERSION = 1

    # magic, version, flags, page_id, page_lsn
    HEADER_FORMAT = "<4sHHIQ"
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 20 bytes
    PAGE_LSN_OFFSET = struct.calcsize("<4sHHI")  # 12
    MAX_PAYLOAD = PAGE_SIZE - HEADER_SIZE

    def __init__(self, page_id: int, payload: bytes = b"", page_lsn: int = 0):
        if len(payload) > self.MAX_PAYLOAD:
            raise ValueError("Row payload is too large for one page")
        self.page_id = page_id
        self.payload = bytes(payload)
        self.page_lsn = page_lsn

    def to_bytes(self, page_lsn: int | None = None) -> bytes:
        lsn = self.page_lsn if page_lsn is None else page_lsn
        header = struct.pack(
            self.HEADER_FORMAT,
            self.MAGIC,
            self.VERSION,
            0,
            self.page_id,
            lsn,
        )
        return header + self.payload + b"\x00" * (self.PAGE_SIZE - self.HEADER_SIZE - len(self.payload))

    @classmethod
    def from_bytes(cls, raw: bytes | bytearray, expected_page_id: int | None = None) -> "RowPage":
        if len(raw) != cls.PAGE_SIZE:
            raise RecoveryError("Invalid transaction page size")
        if raw[:4] == b"\x00\x00\x00\x00":
            # DiskManager.allocate_page creates zero pages; treat them as empty.
            if expected_page_id is None:
                raise RecoveryError("A blank page needs an expected page ID")
            return cls(expected_page_id)

        magic, version, _flags, page_id, page_lsn = struct.unpack_from(cls.HEADER_FORMAT, raw, 0)
        if magic != cls.MAGIC:
            raise RecoveryError("Invalid transaction page magic")
        if version != cls.VERSION:
            raise RecoveryError("Unsupported transaction page version")
        if expected_page_id is not None and page_id != expected_page_id:
            raise RecoveryError(
                f"Page ID mismatch: expected {expected_page_id}, found {page_id}"
            )
        payload = bytes(raw[cls.HEADER_SIZE:]).rstrip(b"\x00")
        return cls(page_id, payload, page_lsn)


def patch_page_lsn(image: bytes, page_lsn: int) -> bytes:
    """Return a page image whose on-page LSN is ``page_lsn``."""
    if len(image) != PAGE_SIZE:
        raise ValueError("A page image must be exactly PAGE_SIZE bytes")
    data = bytearray(image)
    struct.pack_into("<Q", data, RowPage.PAGE_LSN_OFFSET, page_lsn)
    return bytes(data)


def read_page_lsn(raw: bytes | bytearray) -> int:
    """Read the on-page LSN, returning 0 for a freshly allocated zero page."""
    if len(raw) != PAGE_SIZE:
        raise ValueError("A page image must be exactly PAGE_SIZE bytes")
    if raw[:4] == b"\x00\x00\x00\x00":
        return 0
    return struct.unpack_from("<Q", raw, RowPage.PAGE_LSN_OFFSET)[0]
