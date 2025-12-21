from __future__ import annotations

import threading
from typing import Callable, Optional, Any, Dict


class DriverManager:
    """
    Simple driver pool backed by a factory. Provides thread-local acquisition and
    unified close_all for cleanup in concurrent explorers.
    """

    def __init__(self, driver_factory: Callable[[], Any], pool_size: int = 1, warmup: bool = False):
        if not driver_factory:
            raise ValueError("driver_factory is required for DriverManager.")
        self.driver_factory = driver_factory
        self.pool_size = max(1, pool_size)
        self._drivers: set[Any] = set()
        self._lock = threading.Lock()
        self._stats = {"created": 0, "failed": 0, "closed": 0}
        if warmup:
            self.warmup()

    def acquire(self, local: threading.local) -> Any:
        drv = getattr(local, "driver", None)
        if drv is not None:
            return drv
        try:
            drv = self.driver_factory()
            with self._lock:
                self._drivers.add(drv)
                self._stats["created"] += 1
            setattr(local, "driver", drv)
            return drv
        except Exception:
            with self._lock:
                self._stats["failed"] += 1
            raise

    def register(self, driver: Any) -> None:
        with self._lock:
            self._drivers.add(driver)
            self._stats["created"] += 1

    def warmup(self) -> None:
        """
        Pre-create up to pool_size drivers for faster first use in concurrent mode.
        """
        with self._lock:
            needed = self.pool_size - len(self._drivers)
        for _ in range(max(0, needed)):
            try:
                drv = self.driver_factory()
                with self._lock:
                    self._drivers.add(drv)
                    self._stats["created"] += 1
            except Exception:
                with self._lock:
                    self._stats["failed"] += 1
                continue

    def close_all(self) -> None:
        with self._lock:
            drivers = list(self._drivers)
            self._drivers.clear()
        seen = set()
        for drv in drivers:
            if drv in seen:
                continue
            seen.add(drv)
            try:
                drv.close()
                with self._lock:
                    self._stats["closed"] += 1
            except Exception:
                continue

    def health(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._stats, active=len(self._drivers))
