"""Bounded in-process reuse with explicit keys and observable eviction."""

from collections import OrderedDict
from collections.abc import Hashable
from pathlib import Path
from threading import RLock
from typing import Any


def file_version(path: Path) -> tuple[str, int, int, int, int]:
    """Identity for files managed with ordinary filesystem writes/replacements."""
    path = path.absolute()
    stat = path.stat()
    return str(path), stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


class BoundedCache:
    """LRU with entry and caller-supplied byte-cost bounds.

    Stored objects must be treated as immutable. No disk persistence or pickle
    deserialization is involved. Callers own dependency/version key semantics.
    """

    def __init__(self, max_entries: int = 96, max_bytes: int = 64 * 1024 * 1024):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("Cache limits must be positive")
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self.items: OrderedDict[Hashable, tuple[Any, int]] = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = 0
        self.lock = RLock()

    def get(self, key: Hashable) -> Any:
        with self.lock:
            if key not in self.items:
                self.misses += 1
                return None
            self.hits += 1
            value, _cost = self.items[key]
            self.items.move_to_end(key)
            return value

    def put(self, key: Hashable, value: Any, cost: int = 1) -> Any:
        if cost < 0:
            raise ValueError("Negative cache cost")
        with self.lock:
            if key in self.items:
                self.bytes -= self.items.pop(key)[1]
            if cost > self.max_bytes:
                return value
            self.items[key] = value, cost
            self.bytes += cost
            while len(self.items) > self.max_entries or self.bytes > self.max_bytes:
                self.bytes -= self.items.popitem(last=False)[1][1]
                self.evictions += 1
            return value

    def info(self) -> dict[str, int]:
        with self.lock:
            return {
                "entries": len(self.items),
                "cost_bytes": self.bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "max_entries": self.max_entries,
                "max_cost_bytes": self.max_bytes,
            }
