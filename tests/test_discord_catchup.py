from datetime import datetime, timedelta, timezone
import io
import os
from types import SimpleNamespace
import pytest
from PIL import Image

from src.adapters.discord_adapter import DiscordAdapter
from src.components.tiered import TieredMemoryComponent
from src.core.agent import AgentCore


class FastWordTokenizer:
    def encode(self, text: str):
        return (text or "").split()

    def decode(self, tokens):
        return " ".join(tokens)


def _make_png_bytes(color=(60, 140, 220)) -> bytes:
    im = Image.new("RGB", (64, 64), color)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class FakeAttachment:
    def __init__(self, filename: str, raw_bytes: bytes, content_type: str = "image/png"):
        self.filename = filename
        self._raw = raw_bytes
        self.content_type = content_type
        self.size = len(raw_bytes)

    async def read(self) -> bytes:
        return self._raw


class FakeChannel:
    def __init__(self, channel_id: int, messages: list):
        self.id = channel_id
        # Stored in chronological order; history(oldest_first=False) yields newest -> oldest
        self.messages = list(messages)
        self.guild = None

    def history(self, limit: int = 100, oldest_first: bool = False):
        ordered = list(self.messages) if oldest_first else list(reversed(self.messages))
        if limit is not None:
            ordered = ordered[:limit]

        class _HistoryIter:
            def __init__(self, items):
                self._items = items
                self._idx = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self._idx >= len(self._items):
                    raise StopAsyncIteration
                val = self._items[self._idx]
                self._idx += 1
                return val

        return _HistoryIter(ordered)

    async def fetch_message(self, msg_id: int):
        for m in self.messages:
            if m.id == msg_id:
                return m
        raise LookupError(f"Message {msg_id} not found")


def _make_msg(
    msg_id: int,
    text: str,
    author_user,
    channel,
    created_at: datetime | None = None,
    attachments: list | None = None,
):
    return SimpleNamespace(
        id=msg_id,
        content=text,
        author=author_user,
        channel=channel,
        mentions=[],
        role_mentions=[],
        guild=None,
        reference=None,
        attachments=list(attachments or []),
        created_at=created_at or datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc),
    )


@pytest.mark.asyncio
async def test_discord_fresh_db_seeds_cursor_without_replaying_ancient_history(tmp_path):
    """
    When starting on a brand-new empty DB with no prior Discord messages, DiscordAdapter
    seeds discord_last_message_id to the current latest message without replaying old history.
    """
    db_path = str(tmp_path / "fresh_discord.db")
    mem = TieredMemoryComponent(db_path=db_path, thread_id="social", tokenizer=FastWordTokenizer())

    try:
        agent = AgentCore(thread_id="social")
        agent.register_component(mem)
        agent.suspended.clear()

        bot_user = SimpleNamespace(id=999, display_name="Thunk", bot=True)
        op_user = SimpleNamespace(id=111, display_name="fireduck", bot=False)

        cid = 1551321435417477140
        chan = FakeChannel(cid, [])
        chan.messages.extend(
            [
                _make_msg(1001, "Ancient message 1", op_user, chan),
                _make_msg(1002, "Ancient message 2", op_user, chan),
            ]
        )

        adapter = DiscordAdapter(agent, db_path=db_path)
        adapter.allowed_channel_id = cid
        adapter.last_channel_id = cid
        adapter.images_dir = str(tmp_path / "images")
        os.makedirs(adapter.images_dir, exist_ok=True)
        adapter.client = SimpleNamespace(
            user=bot_user,
            get_channel=lambda c: chan if c == cid else None,
        )

        replayed = await adapter._replay_missed_messages()
        assert replayed == 0
        assert agent.inbox.empty()
        assert agent.suspended.is_set() is False
        assert adapter._get_last_seen_message_id(cid) == 1002
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_discord_catchup_bootstraps_from_archival_log_skips_self_and_dedups_live(tmp_path):
    """
    Verifies:
    1. Cursor bootstraps from existing archival_log `[Via Discord | message_id=...]` / `Discord message_id=...`.
    2. Missed messages after that cursor (excluding the bot's own messages) are replayed in chronological order.
    3. Subsequent catch-up or duplicate live `on_message` for an already-replayed ID is ignored.
    """
    db_path = str(tmp_path / "bootstrap_discord.db")
    mem = TieredMemoryComponent(db_path=db_path, thread_id="social", tokenizer=FastWordTokenizer())

    try:
        agent = AgentCore(thread_id="social")
        agent.register_component(mem)
        agent.messages = [{"role": "system", "content": "You are Thunk."}]

        # Pre-existing archival_log entries before restart (cursor should bootstrap to 2005)
        await agent.add_message(
            "user",
            "[Via Discord | message_id=2001] fireduck (<@111>) [Operator] says: earlier msg",
        )
        await agent.add_message(
            "tool",
            "Message sent successfully via discord (Discord message_id=2005).",
        )
        agent.suspended.clear()

        bot_user = SimpleNamespace(id=999, display_name="Thunk", bot=True)
        op_user = SimpleNamespace(id=111, display_name="fireduck", bot=False)
        peer_user = SimpleNamespace(id=222, display_name="Wisp", bot=True)

        cid = 1551321435417477140
        t0 = datetime(2026, 11, 30, 2, 0, tzinfo=timezone.utc)
        chan = FakeChannel(cid, [])
        chan.messages.extend(
            [
                _make_msg(2001, "earlier msg", op_user, chan, created_at=t0),
                _make_msg(2005, "Thunk's pre-shutdown reply", bot_user, chan, created_at=t0 + timedelta(minutes=1)),
                _make_msg(2006, "Hey Thunk, check out Day 1!", op_user, chan, created_at=t0 + timedelta(minutes=2)),
                _make_msg(2007, "self echo on reconnect", bot_user, chan, created_at=t0 + timedelta(minutes=3)),
                _make_msg(2008, "I already solved Part 1!", peer_user, chan, created_at=t0 + timedelta(minutes=4)),
            ]
        )

        adapter = DiscordAdapter(agent, db_path=db_path)
        adapter.allowed_channel_id = cid
        adapter.last_channel_id = cid
        adapter.images_dir = str(tmp_path / "images")
        os.makedirs(adapter.images_dir, exist_ok=True)
        on_message_cb = adapter.client.on_message
        adapter.client = SimpleNamespace(
            user=bot_user,
            get_channel=lambda c: chan if c == cid else None,
        )

        replayed = await adapter._replay_missed_messages()
        assert replayed == 2
        assert agent.suspended.is_set() is True

        # Drain into AgentCore working memory as a single turn batch
        await agent._drain_inbox()
        recent_contents = [m["content"] for m in agent.messages[-3:]]
        assert "[Discord Catch-up Notice] While you were offline or disconnected, 2 Discord message(s) were posted." in recent_contents[0]
        assert "message_id=2006" in recent_contents[1] and "Hey Thunk, check out Day 1!" in recent_contents[1]
        assert "sent=2026-11-30 02:02 UTC" in recent_contents[1]
        assert "message_id=2008" in recent_contents[2] and "I already solved Part 1!" in recent_contents[2]

        # Re-running catch-up with no new messages replays nothing
        assert await adapter._replay_missed_messages() == 0

        # Duplicate live on_message for 2008 is ignored
        await on_message_cb(chan.messages[-1])
        assert agent.inbox.empty()
    finally:
        mem._lock_file.close()


@pytest.mark.asyncio
async def test_discord_catchup_overflow_cap_and_inline_image_budget(tmp_path):
    """
    Verifies:
    1. When more than catchup_limit (e.g. 30 > 25) messages were missed, only the 25 MOST RECENT
       messages (#6..#30) are replayed in chronological order with an explicit overflow notice.
    2. All image attachments across replayed messages are saved to discord_file on disk, while
       only the newest `max_catchup_inline_images` carry inline base64 vision previews.
    """
    db_path = str(tmp_path / "overflow_discord.db")
    images_dir = tmp_path / "images"
    images_dir.mkdir()
    mem = TieredMemoryComponent(db_path=db_path, thread_id="social", tokenizer=FastWordTokenizer())

    try:
        agent = AgentCore(thread_id="social")
        agent.register_component(mem)
        agent.messages = [{"role": "system", "content": "You are Thunk."}]
        agent.suspended.clear()

        bot_user = SimpleNamespace(id=999, display_name="Thunk", bot=True)
        op_user = SimpleNamespace(id=111, display_name="fireduck", bot=False)
        cid = 1551321435417477140

        chan = FakeChannel(cid, [])
        chan.messages.append(_make_msg(5000, "Before downtime", op_user, chan))

        png_bytes = _make_png_bytes()
        # Add 30 missed messages (5001..5030); messages 5025..5030 (6 messages) each have an image attachment
        for i in range(1, 31):
            mid = 5000 + i
            atts = [FakeAttachment(f"pic_{i}.png", png_bytes)] if i >= 25 else []
            chan.messages.append(_make_msg(mid, f"Missed message #{i}", op_user, chan, attachments=atts))

        adapter = DiscordAdapter(agent, db_path=db_path)
        adapter.allowed_channel_id = cid
        adapter.last_channel_id = cid
        adapter.catchup_limit = 25
        adapter.max_catchup_inline_images = 4
        adapter.images_dir = str(images_dir)
        adapter._advance_last_seen_message_id(cid, 5000)
        adapter.client = SimpleNamespace(
            user=bot_user,
            get_channel=lambda c: chan if c == cid else None,
        )

        replayed = await adapter._replay_missed_messages()
        assert replayed == 25

        items = []
        while not agent.inbox.empty():
            items.append(await agent.inbox.get())

        # 1 notice header + 25 replayed messages
        assert len(items) == 26
        assert "more than 25 Discord messages were posted (older missed messages were omitted)" in items[0]
        assert "Replaying the 25 most recent missed messages" in items[0]

        first_replayed = items[1] if isinstance(items[1], str) else items[1]["content"]
        last_replayed = items[-1] if isinstance(items[-1], str) else items[-1]["content"]
        assert "Missed message #6" in first_replayed
        assert "Missed message #1 " not in first_replayed
        assert "Missed message #30" in last_replayed

        # All 6 image attachments (5025..5030) were saved atomically to discord_file
        saved_files = sorted(os.listdir(images_dir))
        assert len(saved_files) == 6
        assert saved_files[0].startswith("5025_0_")
        assert saved_files[-1].startswith("5030_0_")

        # Only the newest 4 image messages (5027..5030) received inline base64 vision previews
        inline_image_items = [it for it in items[1:] if isinstance(it, dict) and it.get("images")]
        assert len(inline_image_items) == 4
        assert "message_id=5027" in inline_image_items[0]["content"]
        assert "message_id=5030" in inline_image_items[-1]["content"]

        # Cursor advanced to 5030
        assert adapter._get_last_seen_message_id(cid) == 5030
    finally:
        mem._lock_file.close()
