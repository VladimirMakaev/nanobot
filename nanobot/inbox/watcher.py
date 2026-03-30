"""File-based inbox watcher for external message injection.

External tools write JSON files to ~/.nanobot/inbox/. This module watches
that directory and publishes messages to the MessageBus.
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from loguru import logger

from nanobot.bus.events import InboundMessage, OutboundMessage
from nanobot.bus.queue import MessageBus


class InboxWatcher:
    """Watches a directory for JSON message files and publishes them to the MessageBus.

    Files are expected to be named ``{timestamp_ms}-{random}.json`` so that
    lexicographic sorting preserves chronological order.

    On success the file is deleted.  On parse/validation error the file is
    moved to a ``failed/`` subdirectory for later debugging.
    """

    def __init__(
        self,
        inbox_dir: Path,
        bus: MessageBus,
        poll_interval: float = 2.0,
    ) -> None:
        self.inbox_dir = inbox_dir
        self.bus = bus
        self.poll_interval = poll_interval
        self._running = False
        self._task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start watching the inbox directory. Runs until :meth:`stop` is called."""
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self._running = True
        logger.info("InboxWatcher started – watching %s", self.inbox_dir)
        while self._running:
            try:
                await self._poll()
            except Exception:
                logger.exception("InboxWatcher poll error")
            await asyncio.sleep(self.poll_interval)

    async def stop(self) -> None:
        """Signal the watcher to stop after the current poll cycle."""
        self._running = False
        if self._task is not None:
            self._task.cancel()
            self._task = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _poll(self) -> None:
        """Scan the inbox directory and process any JSON files found."""
        if not self.inbox_dir.exists():
            return
        files = sorted(self.inbox_dir.glob("*.json"))
        for path in files:
            await self._process_file(path)

    async def _process_file(self, path: Path) -> None:
        """Read a JSON message file, publish to bus, and remove/move the file."""
        try:
            raw = path.read_text(encoding="utf-8")
            data: dict[str, Any] = json.loads(raw)
        except Exception as exc:
            logger.warning("Failed to process inbox file {}: {}", path.name, exc)
            self._move_to_failed(path)
            return

        mode = data.get("mode", "notify")  # "notify" (outbound) or "inject" (inbound)

        if mode == "inject":
            # Inbound: enters agent loop as a user message
            msg = self._build_inbound_message(data)
            await self.bus.publish_inbound(msg)
            logger.info("Published inbox INBOUND message from {} (file: {})", data.get("source", "unknown"), path.name)
        else:
            # Notify: direct delivery to channel, no agent processing
            msg = OutboundMessage(
                channel=data.get("channel", "telegram"),
                chat_id=data.get("chat_id", ""),
                content=data.get("content", ""),
            )
            await self.bus.publish_outbound(msg)
            logger.info("Published inbox OUTBOUND notification from {} (file: {})", data.get("source", "unknown"), path.name)

        try:
            path.unlink()
        except OSError as exc:
            logger.warning("Could not delete inbox file {}: {}", path.name, exc)

    @staticmethod
    def _build_inbound_message(data: dict[str, Any]) -> InboundMessage:
        """Construct an :class:`InboundMessage` from parsed JSON *data*."""
        content = data.get("content", "")
        prefixed_content = f"[System: external] {content}"

        return InboundMessage(
            channel=data.get("channel", "cli"),
            sender_id=data.get("sender_id", "system"),
            chat_id=data.get("chat_id", ""),
            content=prefixed_content,
            timestamp=datetime.now(),
            metadata=data.get("metadata", {}),
        )

    def _move_to_failed(self, path: Path) -> None:
        """Move a problematic file to the ``failed/`` subdirectory."""
        failed_dir = self.inbox_dir / "failed"
        failed_dir.mkdir(parents=True, exist_ok=True)
        dest = failed_dir / path.name
        try:
            path.rename(dest)
            logger.info("Moved failed inbox file to %s", dest)
        except OSError as exc:
            logger.warning("Could not move failed inbox file %s: %s", path.name, exc)
