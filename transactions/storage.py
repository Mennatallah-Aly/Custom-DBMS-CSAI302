"""Transactional row tables on top of the team's DiskManager and BufferPoolManager.

Each table page stores one row's MVCC version chain as compact UTF-8 JSON:

    [[xmin, xmax, [values...]], ...]

The page header carries a ``page_lsn`` used by ARIES redo.  ``modify_page`` is
the only write path: it pins the page, calls the engine's log callback to append
a full-page UPDATE record, then installs the after-image in the buffer frame and
marks it dirty.  The WAL is forced by ``WALDisk`` before any dirty page reaches
disk, enforcing the write-ahead rule even when the buffer pool evicts a page.
"""

import json
from collections.abc import Callable
from pathlib import Path

from storage.buffer_pool import BufferPoolManager
from storage.disk_manager import DiskManager

from .errors import RecoveryError, RowTooLargeError
from .page import RowPage, patch_page_lsn
from .wal import WriteAheadLog


class WALDisk:
    """DiskManager adapter that forces the WAL before a data page is written."""

    def __init__(self, disk: DiskManager, wal: WriteAheadLog):
        self._disk = disk
        self._wal = wal

    def get_page_count(self) -> int:
        return self._disk.get_page_count()

    def allocate_page(self) -> int:
        return self._disk.allocate_page()

    def read_page(self, page_id: int) -> bytes:
        return self._disk.read_page(page_id)

    def write_page(self, page_id: int, data: bytes) -> None:
        # WAL rule: the log record describing this page image must be durable
        # before the page itself reaches durable storage.
        self._wal.flush(force=True)
        self._disk.write_page(page_id, data)

    def close(self) -> None:
        self._disk.close()


def encode_chain(chain: list) -> bytes:
    data = json.dumps(chain, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if len(data) > RowPage.MAX_PAYLOAD:
        raise RowTooLargeError(
            "Row version chain exceeds one page; update the row fewer times "
            "or use a smaller value"
        )
    return data


def decode_chain(payload: bytes) -> list:
    if not payload:
        return []
    try:
        chain = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RecoveryError("Corrupt row version chain in data page") from exc
    if not isinstance(chain, list):
        raise RecoveryError("Row version chain is not a list")
    return chain


class TableStorage:
    def __init__(
        self,
        path: str | Path,
        name: str,
        columns: tuple[str, ...],
        wal: WriteAheadLog,
        pool_size: int = 64,
        policy: str = "LRU",
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.columns = tuple(columns)
        self.wal = wal
        self._disk = DiskManager(str(self.path))
        self.wal_disk = WALDisk(self._disk, wal)
        self._pool = BufferPoolManager(pool_size, self.wal_disk, policy)
        self._closed = False

    @property
    def pool(self) -> BufferPoolManager:
        return self._pool

    def page_count(self) -> int:
        return self._disk.get_page_count()

    def ensure_page(self, page_id: int) -> None:
        if page_id < 0:
            raise ValueError("Page ID must be non-negative")
        while self._disk.get_page_count() <= page_id:
            self._disk.allocate_page()

    def read_chain(self, page_id: int) -> list | None:
        """Return the version chain stored in a page, or None if it is empty."""
        if page_id < 0:
            raise ValueError("Page ID must be non-negative")
        if page_id >= self.page_count():
            return None
        frame = self._pool.fetch_page(page_id)
        try:
            raw = bytes(frame)
        finally:
            self._pool.unpin_page(page_id)
        page = RowPage.from_bytes(raw, expected_page_id=page_id)
        if not page.payload:
            return None
        return decode_chain(page.payload)

    def modify_page(
        self,
        page_id: int,
        new_payload: bytes,
        log_callback: Callable[[str, int, bytes, bytes], int],
    ) -> int:
        """Log and install a new page image.

        ``log_callback(table, page_id, before_image, after_image) -> lsn`` is
        called while the frame is pinned.  It must append an UPDATE log record
        and return that record's LSN.
        """
        if len(new_payload) > RowPage.MAX_PAYLOAD:
            raise RowTooLargeError("Row payload is too large for one page")
        self.ensure_page(page_id)
        frame = self._pool.fetch_page(page_id)
        changed = False
        try:
            current = RowPage.from_bytes(bytes(frame), expected_page_id=page_id)
            before_image = current.to_bytes()
            after_image = RowPage(page_id, new_payload, page_lsn=0).to_bytes(page_lsn=0)
            lsn = log_callback(self.name, page_id, before_image, after_image)
            frame[:] = patch_page_lsn(after_image, lsn)
            # Modern Python guarantees bytearray slice assignment is in-place,
            # so the buffer-pool frame now holds the after-image.
            changed = True
            return lsn
        finally:
            self._pool.unpin_page(page_id, is_dirty=changed)

    def apply_image(self, page_id: int, image: bytes, lsn: int) -> bool:
        """Idempotently install a WAL page image if ``lsn`` is newer than pageLSN.

        Returns True when the page was changed, False when it already carried a
        pageLSN >= ``lsn``.  Used by redo and by CLR undo during recovery/abort.
        """
        if len(image) != RowPage.PAGE_SIZE:
            raise RecoveryError("WAL page image has an invalid size")
        self.ensure_page(page_id)
        frame = self._pool.fetch_page(page_id)
        changed = False
        try:
            current = RowPage.from_bytes(bytes(frame), expected_page_id=page_id)
            if current.page_lsn >= lsn:
                return False
            frame[:] = patch_page_lsn(image, lsn)
            changed = True
            return True
        finally:
            self._pool.unpin_page(page_id, is_dirty=changed)

    def flush(self) -> None:
        if not self._closed:
            self._pool.flush_all()

    def close(self, flush: bool = True) -> None:
        if self._closed:
            return
        if flush:
            self._pool.flush_all()
        # Closing the DiskManager does not flush buffer-pool frames; on a
        # simulated crash the dirty frames are simply abandoned.
        self._disk.close()
        self._closed = True

    def hit_ratio(self) -> float:
        return self.pool.hit_ratio()
