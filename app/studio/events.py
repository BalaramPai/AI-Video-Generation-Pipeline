from __future__ import annotations

import itertools
import queue
import threading
from collections import deque
from typing import Any


class EventBus:
    """In-process publish/subscribe used to feed Server-Sent Events."""

    def __init__(self, history: int = 200) -> None:
        self._lock = threading.Lock()
        self._counter = itertools.count(1)
        self._recent: deque[dict[str, Any]] = deque(maxlen=history)
        self._subscribers: set[tuple[queue.Queue, str | None]] = set()

    def publish(
        self,
        event_type: str,
        project_id: str | None,
        data: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = {
            "id": next(self._counter),
            "type": event_type,
            "project_id": project_id,
            "data": data or {},
        }
        with self._lock:
            self._recent.append(event)
            targets = [
                channel
                for channel, wanted in self._subscribers
                if wanted is None or wanted == project_id
            ]
        for channel in targets:
            try:
                channel.put_nowait(event)
            except queue.Full:
                pass
        return event

    def subscribe(
        self,
        project_id: str | None = None,
        after_id: int = 0,
    ) -> tuple[queue.Queue, tuple[queue.Queue, str | None]]:
        channel: queue.Queue = queue.Queue(maxsize=500)
        entry = (channel, project_id)
        with self._lock:
            for event in self._recent:
                if event["id"] > after_id and (
                    project_id is None or event["project_id"] == project_id
                ):
                    channel.put_nowait(event)
            self._subscribers.add(entry)
        return channel, entry

    def unsubscribe(self, entry: tuple[queue.Queue, str | None]) -> None:
        with self._lock:
            self._subscribers.discard(entry)
