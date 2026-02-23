"""Tests for the inbox watcher and inject CLI command."""

import asyncio
import json
import time
from pathlib import Path

import pytest

from nanobot.bus.events import InboundMessage
from nanobot.bus.queue import MessageBus
from nanobot.inbox.watcher import InboxWatcher


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_inbox_file(
    inbox_dir: Path,
    content: str = "hello",
    channel: str = "telegram",
    chat_id: str = "123",
    sender_id: str = "system",
    source: str = "test",
    mode: str = "inject",
    *,
    timestamp_ms: int | None = None,
    suffix: str = "aaa",
    raw: str | None = None,
) -> Path:
    """Write a JSON message file into *inbox_dir* and return the path."""
    inbox_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp_ms or int(time.time() * 1000)
    filename = f"{ts}-{suffix}.json"
    path = inbox_dir / filename
    if raw is not None:
        path.write_text(raw, encoding="utf-8")
    else:
        payload = {
            "source": source,
            "channel": channel,
            "chat_id": chat_id,
            "sender_id": sender_id,
            "content": content,
            "mode": mode,
            "metadata": {"test": True},
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# InboxWatcher — message processing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_watcher_picks_up_file_and_creates_inbound_message(tmp_path) -> None:
    """Watcher reads a valid JSON file and publishes an InboundMessage."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    _write_inbox_file(inbox, content="pipeline done", channel="telegram", chat_id="42")

    # Run a single poll cycle (don't start the infinite loop)
    await watcher._poll()

    assert bus.inbound_size == 1
    msg: InboundMessage = await bus.consume_inbound()
    assert msg.channel == "telegram"
    assert msg.chat_id == "42"
    assert msg.sender_id == "system"
    assert "[System: external] pipeline done" == msg.content
    assert msg.metadata == {"test": True}


@pytest.mark.asyncio
async def test_watcher_deletes_file_after_processing(tmp_path) -> None:
    """After successful processing the source file is removed."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    path = _write_inbox_file(inbox)
    assert path.exists()

    await watcher._poll()

    assert not path.exists()


@pytest.mark.asyncio
async def test_watcher_moves_malformed_json_to_failed(tmp_path) -> None:
    """Malformed JSON is moved to the ``failed/`` subdirectory."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    path = _write_inbox_file(inbox, raw="NOT VALID JSON {{{{", suffix="bad")
    assert path.exists()

    await watcher._poll()

    # Original file should be gone from inbox root
    assert not path.exists()

    # It should now live in failed/
    failed = inbox / "failed" / path.name
    assert failed.exists()
    assert failed.read_text() == "NOT VALID JSON {{{{"

    # Nothing should have been published
    assert bus.inbound_size == 0


@pytest.mark.asyncio
async def test_watcher_processes_files_in_timestamp_order(tmp_path) -> None:
    """Files are processed in lexicographic (timestamp) order."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    # Write files with explicit timestamps so ordering is deterministic
    _write_inbox_file(inbox, content="second", timestamp_ms=2000, suffix="bbb")
    _write_inbox_file(inbox, content="first", timestamp_ms=1000, suffix="aaa")
    _write_inbox_file(inbox, content="third", timestamp_ms=3000, suffix="ccc")

    await watcher._poll()

    assert bus.inbound_size == 3

    msg1 = await bus.consume_inbound()
    msg2 = await bus.consume_inbound()
    msg3 = await bus.consume_inbound()

    assert "first" in msg1.content
    assert "second" in msg2.content
    assert "third" in msg3.content


@pytest.mark.asyncio
async def test_watcher_creates_inbox_dir_on_start(tmp_path) -> None:
    """InboxWatcher.start() creates the inbox directory if it doesn't exist."""
    inbox = tmp_path / "new_inbox"
    assert not inbox.exists()

    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    # start() runs forever; launch it and cancel quickly
    task = asyncio.create_task(watcher.start())
    await asyncio.sleep(0.15)
    await watcher.stop()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass

    assert inbox.is_dir()


@pytest.mark.asyncio
async def test_watcher_default_sender_id(tmp_path) -> None:
    """If sender_id is missing from JSON, it defaults to 'system'."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    inbox.mkdir(parents=True, exist_ok=True)
    path = inbox / "100-nosender.json"
    path.write_text(json.dumps({"content": "hi", "channel": "slack", "chat_id": "c1", "mode": "inject"}))

    await watcher._poll()

    msg = await bus.consume_inbound()
    assert msg.sender_id == "system"


@pytest.mark.asyncio
async def test_watcher_notify_mode_publishes_outbound(tmp_path) -> None:
    """Files with mode='notify' publish to outbound (direct delivery, no agent)."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    _write_inbox_file(inbox, content="step done", channel="telegram", chat_id="42", mode="notify")

    await watcher._poll()

    # Should be outbound, not inbound
    assert bus.inbound_size == 0
    msg = await bus.consume_outbound()
    assert msg.channel == "telegram"
    assert msg.chat_id == "42"
    assert msg.content == "step done"


@pytest.mark.asyncio
async def test_watcher_default_mode_is_notify(tmp_path) -> None:
    """Files without a mode field default to 'notify' (outbound)."""
    inbox = tmp_path / "inbox"
    bus = MessageBus()
    watcher = InboxWatcher(inbox, bus, poll_interval=0.1)

    inbox.mkdir(parents=True, exist_ok=True)
    path = inbox / "100-nomode.json"
    path.write_text(json.dumps({"content": "hello", "channel": "telegram", "chat_id": "1"}))

    await watcher._poll()

    # No mode → defaults to notify → outbound
    assert bus.inbound_size == 0
    msg = await bus.consume_outbound()
    assert msg.content == "hello"


# ---------------------------------------------------------------------------
# nanobot inject CLI
# ---------------------------------------------------------------------------


def test_inject_command_writes_json_to_inbox(tmp_path, monkeypatch) -> None:
    """The inject command writes a valid JSON file to the inbox directory."""
    from typer.testing import CliRunner
    from nanobot.cli.commands import app

    # Point get_data_dir to the temp directory so we don't touch real ~/.nanobot
    monkeypatch.setattr("nanobot.config.loader.get_data_dir", lambda: tmp_path)

    runner = CliRunner()
    result = runner.invoke(app, [
        "inject",
        "Pipeline done",
        "--channel", "telegram",
        "--chat-id", "999",
        "--source", "ralph",
    ])

    assert result.exit_code == 0, result.output

    inbox_dir = tmp_path / "inbox"
    assert inbox_dir.is_dir()

    files = list(inbox_dir.glob("*.json"))
    assert len(files) == 1

    data = json.loads(files[0].read_text())
    assert data["content"] == "Pipeline done"
    assert data["channel"] == "telegram"
    assert data["chat_id"] == "999"
    assert data["source"] == "ralph"
    assert data["sender_id"] == "system"


def test_inject_command_default_options(tmp_path, monkeypatch) -> None:
    """The inject command uses sensible defaults for optional arguments."""
    from typer.testing import CliRunner
    from nanobot.cli.commands import app

    monkeypatch.setattr("nanobot.config.loader.get_data_dir", lambda: tmp_path)

    runner = CliRunner()
    result = runner.invoke(app, ["inject", "Hello world"])

    assert result.exit_code == 0, result.output

    files = list((tmp_path / "inbox").glob("*.json"))
    assert len(files) == 1

    data = json.loads(files[0].read_text())
    assert data["channel"] == "telegram"
    assert data["source"] == "cli"
    assert data["content"] == "Hello world"
