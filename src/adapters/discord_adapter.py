import asyncio
from collections import deque
from datetime import timezone
import os
import re
import sqlite3
from typing import List, Optional, Tuple
import discord
from src.core.agent import AgentCore
from src.utils.config import load_config
from src.utils.image import downsize_image_bytes, encode_jpeg_data_url, save_image_atomic

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
DOCUMENT_EXTENSIONS = (".pdf", ".epub")
TEXT_EXTENSIONS = (
    ".txt", ".md", ".markdown", ".json", ".jsonl", ".py", ".sh",
    ".toml", ".yaml", ".yml", ".csv", ".log", ".xml", ".html",
    ".css", ".js", ".ts", ".sql", ".ini", ".cfg"
)
MAX_TEXT_ATTACHMENT_BYTES = 2 * 1024 * 1024
MAX_DOC_ATTACHMENT_BYTES = 25 * 1024 * 1024
ARCHIVAL_DISCORD_ID_RE = re.compile(
    r"\[Via Discord \| (?:[^\]]*\b)?message_id=(\d+)\]|Discord message_id=(\d+)"
)


class DiscordAdapter:
    """
    Connects the AgentCore to a Discord bot.
    Listens for messages in a specific channel to wake the agent, replays missed
    channel history on startup/reconnect up to `catchup_limit`, and publishes the
    agent's explicit `send_to_operator` events back to Discord.
    """
    def __init__(self, agent: AgentCore, db_path: Optional[str] = None):
        self.agent = agent
        self.config = load_config()
        
        discord_cfg = self.config.get("discord", {})
        self.token = discord_cfg.get("bot_token")
        self.allowed_channel_id = discord_cfg.get("allowed_channel_id")
        self.catchup_limit = int(discord_cfg.get("catchup_limit", 25))
        self.max_catchup_inline_images = int(discord_cfg.get("max_catchup_inline_images", 4))
        self._explicit_db_path = db_path
        libs = self.config.get("file_reader", {}).get("libraries", {})
        self.images_dir = (
            discord_cfg.get("files_dir")
            or discord_cfg.get("images_dir")
            or libs.get("discord_file")
            or libs.get("discord_images")
        )
        if self.images_dir:
            os.makedirs(self.images_dir, exist_ok=True)
        
        # Need message content intent to read what users say
        intents = discord.Intents.default()
        intents.message_content = True
        self.client = discord.Client(intents=intents)
        
        # We need to know where to send messages back
        # If allowed_channel_id is set, we use that. 
        # Otherwise, we reply to the last channel we saw a message in.
        self.last_channel_id = self.allowed_channel_id

        self._catchup_lock = asyncio.Lock()
        self._last_seen_ids: dict[int, int] = {}
        self._processed_order: deque[int] = deque()
        self._processed_set: set[int] = set()

        self._setup_events()

    def _is_self_role(self, role) -> bool:
        """Returns True if the Discord role represents this bot/agent."""
        tags = getattr(role, "tags", None)
        if tags is not None and self.client.user and getattr(tags, "bot_id", None) == self.client.user.id:
            return True
        role_name = (getattr(role, "name", "") or "").strip().lower()
        if not role_name:
            return False
        if self.client.user and getattr(self.client.user, "display_name", "").strip().lower() == role_name:
            return True
        if self.agent and getattr(self.agent, "name", "").strip().lower() == role_name:
            return True
        return False

    def _expand_mentions(self, text: str, mentions: list = None, role_mentions: list = None, guild=None) -> str:
        """Expands raw <@ID>, <@!ID>, and <@&ROLE_ID> tags into @DisplayName (<@ID>)."""
        if not text:
            return ""

        expanded_user_ids = set()
        for user in mentions or []:
            if user.id in expanded_user_ids:
                continue
            expanded_user_ids.add(user.id)
            if self.client.user and user == self.client.user:
                replacement = f"@{user.display_name} (you, <@{user.id}>)"
            else:
                replacement = f"@{user.display_name} (<@{user.id}>)"
            text = text.replace(f"<@{user.id}>", replacement).replace(f"<@!{user.id}>", replacement)

        for raw_uid in set(re.findall(r"<@!?(\d+)>", text)):
            uid = int(raw_uid)
            if uid in expanded_user_ids:
                continue
            user = None
            if guild is not None and hasattr(guild, "get_member"):
                user = guild.get_member(uid)
            if user is None and hasattr(self.client, "get_user"):
                user = self.client.get_user(uid)
            if user is not None:
                expanded_user_ids.add(uid)
                if self.client.user and user == self.client.user:
                    replacement = f"@{user.display_name} (you, <@{uid}>)"
                else:
                    replacement = f"@{user.display_name} (<@{uid}>)"
                text = text.replace(f"<@{uid}>", replacement).replace(f"<@!{uid}>", replacement)

        expanded_role_ids = set()
        for role in role_mentions or []:
            if role.id in expanded_role_ids:
                continue
            expanded_role_ids.add(role.id)
            if self._is_self_role(role):
                replacement = f"@{role.name} (you, <@&{role.id}>)"
            else:
                replacement = f"@{role.name} (<@&{role.id}>)"
            text = text.replace(f"<@&{role.id}>", replacement)

        if guild is not None and hasattr(guild, "get_role"):
            for raw_rid in set(re.findall(r"<@&(\d+)>", text)):
                rid = int(raw_rid)
                if rid in expanded_role_ids:
                    continue
                role = guild.get_role(rid)
                if role is not None:
                    expanded_role_ids.add(rid)
                    if self._is_self_role(role):
                        replacement = f"@{role.name} (you, <@&{rid}>)"
                    else:
                        replacement = f"@{role.name} (<@&{rid}>)"
                    text = text.replace(f"<@&{rid}>", replacement)

        return text

    def _resolve_db_path(self) -> Optional[str]:
        if self._explicit_db_path:
            return self._explicit_db_path
        for comp in getattr(self.agent, "components", []) or []:
            if comp.__class__.__name__ == "TieredMemoryComponent" and getattr(comp, "db_path", None):
                return comp.db_path
        return self.config.get("memory", {}).get("db_path")

    def _connect_db(self) -> Optional[sqlite3.Connection]:
        db_path = self._resolve_db_path()
        if not db_path:
            return None
        if not self._explicit_db_path and not os.path.exists(db_path):
            return None
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS memory_settings (key TEXT PRIMARY KEY, value TEXT)"
        )
        return conn

    @staticmethod
    def _cursor_key(channel_id: int) -> str:
        return f"discord_last_message_id:{int(channel_id)}"

    def _mark_processed(self, message_id: int) -> None:
        mid = int(message_id)
        if mid in self._processed_set:
            return
        self._processed_set.add(mid)
        self._processed_order.append(mid)
        while len(self._processed_order) > 500:
            evicted = self._processed_order.popleft()
            self._processed_set.discard(evicted)

    def _get_last_seen_message_id(self, channel_id: int) -> Optional[int]:
        cid = int(channel_id)
        if cid in self._last_seen_ids:
            return self._last_seen_ids[cid]

        conn = self._connect_db()
        if conn is None:
            return None

        try:
            key = self._cursor_key(cid)
            row = conn.execute(
                "SELECT value FROM memory_settings WHERE key = ?",
                (key,),
            ).fetchone()
            if row and row[0] and str(row[0]).strip().isdigit():
                val = int(str(row[0]).strip())
                self._last_seen_ids[cid] = val
                return val

            # Bootstrap from archival_log if this DB already logged Discord messages before cursor tracking existed
            has_archival = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='archival_log'"
            ).fetchone()
            if has_archival:
                rows = conn.execute(
                    "SELECT content FROM archival_log WHERE content LIKE '%message_id=%' ORDER BY id DESC LIMIT 250"
                ).fetchall()
                max_id = 0
                for (text,) in rows:
                    if not text:
                        continue
                    for m in ARCHIVAL_DISCORD_ID_RE.finditer(str(text)):
                        raw_id = m.group(1) or m.group(2)
                        if raw_id and raw_id.isdigit():
                            max_id = max(max_id, int(raw_id))
                if max_id > 0:
                    with conn:
                        conn.execute(
                            "INSERT OR REPLACE INTO memory_settings (key, value) VALUES (?, ?)",
                            (key, str(max_id)),
                        )
                    self._last_seen_ids[cid] = max_id
                    return max_id
            return None
        except Exception as e:
            print(f"[Discord Warning] Failed reading Discord cursor for channel {cid}: {e}")
            return None
        finally:
            conn.close()

    def _advance_last_seen_message_id(self, channel_id: int, message_id: int) -> None:
        cid = int(channel_id)
        mid = int(message_id)
        if mid <= 0:
            return
        prev = self._last_seen_ids.get(cid, 0)
        if mid <= prev:
            return
        self._last_seen_ids[cid] = mid

        conn = self._connect_db()
        if conn is None:
            return
        try:
            key = self._cursor_key(cid)
            with conn:
                row = conn.execute(
                    "SELECT value FROM memory_settings WHERE key = ?",
                    (key,),
                ).fetchone()
                db_prev = int(str(row[0]).strip()) if (row and row[0] and str(row[0]).strip().isdigit()) else 0
                if mid > db_prev:
                    conn.execute(
                        "INSERT OR REPLACE INTO memory_settings (key, value) VALUES (?, ?)",
                        (key, str(mid)),
                    )
        except Exception as e:
            print(f"[Discord Warning] Failed saving Discord cursor for channel {cid}: {e}")
        finally:
            conn.close()

    @staticmethod
    def _count_image_attachments(message) -> int:
        count = 0
        for attachment in getattr(message, "attachments", []) or []:
            ctype = (getattr(attachment, "content_type", None) or "").lower()
            ext = os.path.splitext((getattr(attachment, "filename", "") or "").lower())[1]
            if ctype.startswith("image/") or ext in IMAGE_EXTENSIONS:
                count += 1
        return count

    async def _format_discord_message(
        self,
        message,
        include_inline_images: bool = True,
        is_catchup: bool = False,
    ) -> Tuple[str, List[str]]:
        """Formats a Discord Message (expanding mentions, reply context, and saving attachments)."""
        content = self._expand_mentions(
            message.content,
            getattr(message, "mentions", None),
            getattr(message, "role_mentions", None),
            getattr(message, "guild", None),
        )

        # Check if this message is a reply to another message
        reply_context = ""
        if message.reference and message.reference.message_id:
            ref_id = message.reference.message_id
            ref_msg = message.reference.resolved if isinstance(message.reference.resolved, discord.Message) else None
            if ref_msg is None:
                try:
                    ref_msg = await message.channel.fetch_message(ref_id)
                except Exception:
                    ref_msg = None
            if ref_msg is not None:
                ref_author = "you" if ref_msg.author == self.client.user else ref_msg.author.display_name
                ref_text = self._expand_mentions(
                    ref_msg.content or "",
                    getattr(ref_msg, "mentions", None),
                    getattr(ref_msg, "role_mentions", None),
                    getattr(ref_msg, "guild", None) or getattr(message, "guild", None),
                )
                ref_snippet = ref_text[:120].replace("\n", " ")
                reply_context = f' (replying to message_id={ref_id} by {ref_author}: "{ref_snippet}")'
            else:
                reply_context = f" (replying to message_id={ref_id})"

        # Process any attachments (images, text files, or unsupported binary files) on the message
        attached_images: List[str] = []
        attachment_notes: List[str] = []
        for idx, attachment in enumerate(getattr(message, "attachments", []) or []):
            ctype = (attachment.content_type or "").lower()
            ctype_label = attachment.content_type or "unknown"
            size_bytes = getattr(attachment, "size", 0) or 0
            ext = os.path.splitext(attachment.filename.lower())[1]
            stem = os.path.splitext(os.path.basename(attachment.filename))[0]
            safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_") or "attachment"

            if ctype.startswith("image/") or ext in IMAGE_EXTENSIONS:
                try:
                    raw_bytes = await attachment.read()
                    jpeg_bytes, width, height = downsize_image_bytes(raw_bytes, max_edge=1024)
                    if include_inline_images:
                        attached_images.append(encode_jpeg_data_url(jpeg_bytes))

                    saved_name = f"{message.id}_{idx}_{safe_stem}.jpg"
                    if self.images_dir:
                        dest_path = os.path.join(self.images_dir, saved_name)
                        save_image_atomic(jpeg_bytes, dest_path)
                        extra_hint = (
                            ""
                            if include_inline_images
                            else " — use view_image on library 'discord_file' to inspect"
                        )
                        attachment_notes.append(
                            f"[Attached Image: '{attachment.filename}' ({width}x{height}px, saved in library 'discord_file' as '{saved_name}'{extra_hint})]"
                        )
                    else:
                        attachment_notes.append(
                            f"[Attached Image: '{attachment.filename}' ({width}x{height}px)]"
                        )
                except Exception as e:
                    print(f"[Discord Error] Failed to process image attachment '{attachment.filename}': {e}")
                    attachment_notes.append(
                        f"[Attached File: '{attachment.filename}' (type: {ctype_label}, size: {size_bytes} bytes — failed to load image: {e})]"
                    )
            elif (
                (ctype == "application/pdf" or ctype == "application/epub+zip" or ext in DOCUMENT_EXTENSIONS)
                and size_bytes <= MAX_DOC_ATTACHMENT_BYTES
                and self.images_dir
            ):
                try:
                    raw_bytes = await attachment.read()
                    safe_ext = ext if ext in DOCUMENT_EXTENSIONS else (".pdf" if "pdf" in ctype else ".epub")
                    saved_name = f"{message.id}_{idx}_{safe_stem}{safe_ext}"
                    dest_path = os.path.join(self.images_dir, saved_name)
                    save_image_atomic(raw_bytes, dest_path)
                    attachment_notes.append(
                        f"[Attached Document: '{attachment.filename}' (type: {ctype_label}, size: {size_bytes} bytes, saved in library 'discord_file' as '{saved_name}' — use read_file or view_image on library 'discord_file' to inspect)]"
                    )
                except Exception as e:
                    print(f"[Discord Error] Failed to save document attachment '{attachment.filename}': {e}")
                    attachment_notes.append(
                        f"[Attached File: '{attachment.filename}' (type: {ctype_label}, size: {size_bytes} bytes — attachment not loaded)]"
                    )
            elif (
                (ctype.startswith("text/") or "json" in ctype or "xml" in ctype or ext in TEXT_EXTENSIONS)
                and size_bytes <= MAX_TEXT_ATTACHMENT_BYTES
                and self.images_dir
            ):
                try:
                    raw_bytes = await attachment.read()
                    safe_ext = re.sub(r"[^.A-Za-z0-9]+", "", ext) or ".txt"
                    saved_name = f"{message.id}_{idx}_{safe_stem}{safe_ext}"
                    dest_path = os.path.join(self.images_dir, saved_name)
                    save_image_atomic(raw_bytes, dest_path)
                    attachment_notes.append(
                        f"[Attached File: '{attachment.filename}' (type: {ctype_label}, size: {size_bytes} bytes, saved in library 'discord_file' as '{saved_name}' — use read_file on library 'discord_file' to inspect)]"
                    )
                except Exception as e:
                    print(f"[Discord Error] Failed to save text attachment '{attachment.filename}': {e}")
                    attachment_notes.append(
                        f"[Attached File: '{attachment.filename}' (type: {ctype_label}, size: {size_bytes} bytes — attachment not loaded)]"
                    )
            else:
                attachment_notes.append(
                    f"[Attached File: '{attachment.filename}' (type: {ctype_label}, size: {size_bytes} bytes — attachment not loaded)]"
                )

        if attachment_notes:
            notes_str = "\n".join(attachment_notes)
            content = f"{content}\n{notes_str}".strip() if content else notes_str

        role_tag = "[APP/Agent]" if message.author.bot else "[Operator]"
        sent_tag = ""
        if is_catchup and getattr(message, "created_at", None) is not None:
            try:
                ts_utc = message.created_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                sent_tag = f" | sent={ts_utc}"
            except Exception:
                sent_tag = ""
        payload = (
            f"[Via Discord | message_id={message.id}{sent_tag}] "
            f"{message.author.display_name} (<@{message.author.id}>) {role_tag}{reply_context} says: {content}"
        )
        return payload, attached_images

    async def _replay_missed_messages(self) -> int:
        """
        Fetches missed messages since the last recorded Discord message_id cursor on startup
        or gateway reconnect, replays up to `self.catchup_limit` most recent missed messages
        in chronological order, and adds an overflow notice if more were missed.
        Returns the number of replayed messages.
        """
        if self.catchup_limit <= 0:
            return 0

        target_cid = self.allowed_channel_id or self.last_channel_id
        if not target_cid:
            return 0

        async with self._catchup_lock:
            channel = self.client.get_channel(target_cid)
            if channel is None and hasattr(self.client, "fetch_channel"):
                try:
                    channel = await self.client.fetch_channel(target_cid)
                except Exception as e:
                    print(f"[Discord Warning] Could not fetch channel {target_cid} for catch-up: {e}")
                    return 0
            if channel is None or not hasattr(channel, "history"):
                return 0

            self.last_channel_id = target_cid
            baseline_id = self._get_last_seen_message_id(target_cid)

            # Brand-new DB with no prior Discord cursor: seed cursor to current head without replaying ancient history
            if baseline_id is None:
                try:
                    async for latest_msg in channel.history(limit=1, oldest_first=False):
                        self._advance_last_seen_message_id(target_cid, int(latest_msg.id))
                        self._mark_processed(int(latest_msg.id))
                        print(
                            f"[Discord Catch-up] Seeded initial cursor for channel {target_cid} at message_id={latest_msg.id}."
                        )
                        break
                except Exception as e:
                    print(f"[Discord Warning] Failed seeding initial cursor for channel {target_cid}: {e}")
                return 0

            missed_newest_first = []
            newest_seen_id = baseline_id
            scan_limit = max(self.catchup_limit * 3 + 10, 100)
            try:
                async for msg in channel.history(limit=scan_limit, oldest_first=False):
                    mid = int(msg.id)
                    if mid <= baseline_id:
                        break
                    if mid > newest_seen_id:
                        newest_seen_id = mid
                    if self.client.user and msg.author == self.client.user:
                        continue
                    if mid in self._processed_set:
                        continue
                    missed_newest_first.append(msg)
                    if len(missed_newest_first) > self.catchup_limit:
                        break
            except Exception as e:
                print(f"[Discord Warning] Failed reading channel history for catch-up: {e}")
                return 0

            if not missed_newest_first:
                if newest_seen_id > baseline_id:
                    self._advance_last_seen_message_id(target_cid, newest_seen_id)
                return 0

            overflow = len(missed_newest_first) > self.catchup_limit
            to_replay = list(reversed(missed_newest_first[: self.catchup_limit]))

            # Cap inline vision previews across the catch-up batch to the newest N images
            inline_img_msg_ids: set[int] = set()
            img_budget = max(0, self.max_catchup_inline_images)
            for msg in reversed(to_replay):
                msg_imgs = self._count_image_attachments(msg)
                if msg_imgs > 0 and img_budget > 0:
                    inline_img_msg_ids.add(int(msg.id))
                    img_budget -= msg_imgs

            prepared: List[Tuple[int, str, List[str]]] = []
            for msg in to_replay:
                mid = int(msg.id)
                payload, imgs = await self._format_discord_message(
                    msg,
                    include_inline_images=(mid in inline_img_msg_ids),
                    is_catchup=True,
                )
                prepared.append((mid, payload, imgs))

            if overflow:
                header = (
                    f"[Discord Catch-up Notice] While you were offline or disconnected, more than "
                    f"{self.catchup_limit} Discord messages were posted (older missed messages were omitted). "
                    f"Replaying the {len(prepared)} most recent missed messages in chronological order:"
                )
            else:
                header = (
                    f"[Discord Catch-up Notice] While you were offline or disconnected, "
                    f"{len(prepared)} Discord message(s) were posted. "
                    f"Replaying them in chronological order:"
                )

            # Enqueue header + all missed messages atomically before waking the agent once
            self.agent.inbox.put_nowait(header)
            for mid, payload, imgs in prepared:
                if imgs:
                    self.agent.inbox.put_nowait({"content": payload, "images": list(imgs)})
                else:
                    self.agent.inbox.put_nowait(payload)
                self._mark_processed(mid)

            self._advance_last_seen_message_id(target_cid, newest_seen_id)
            self.agent.suspended.set()
            print(
                f"[Discord Catch-up] Replayed {len(prepared)} missed message(s) "
                f"(overflow={overflow}, cursor={newest_seen_id})."
            )
            return len(prepared)

    def _setup_events(self):
        @self.client.event
        async def on_ready():
            print(f"[Discord] Logged in as {self.client.user}")
            if self.allowed_channel_id:
                print(f"[Discord] Restricted to channel ID: {self.allowed_channel_id}")
            else:
                print("[Discord] Listening on all channels the bot can see.")
            await self._replay_missed_messages()

        @self.client.event
        async def on_message(message):
            # If restricted to a specific channel, ignore others
            if self.allowed_channel_id and message.channel.id != self.allowed_channel_id:
                return

            async with self._catchup_lock:
                mid = int(message.id)
                # Ignore messages from ourselves (still advance cursor)
                if message.author == self.client.user:
                    self._advance_last_seen_message_id(message.channel.id, mid)
                    self._mark_processed(mid)
                    return

                if mid in self._processed_set:
                    self._advance_last_seen_message_id(message.channel.id, mid)
                    return

                # Update the last channel so we know where to reply
                self.last_channel_id = message.channel.id
                payload, attached_images = await self._format_discord_message(
                    message,
                    include_inline_images=True,
                    is_catchup=False,
                )
                self._mark_processed(mid)
                self._advance_last_seen_message_id(message.channel.id, mid)
                print(f"[Discord Incoming] {payload}")

                # Wake the agent up!
                await self.agent.resume(payload, images=attached_images)

        @self.client.event
        async def on_raw_reaction_add(payload: discord.RawReactionActionEvent):
            # Ignore reactions added by ourselves
            if self.client.user and payload.user_id == self.client.user.id:
                return

            # If restricted to a specific channel, ignore others
            if self.allowed_channel_id and payload.channel_id != self.allowed_channel_id:
                return

            self.last_channel_id = payload.channel_id

            # Resolve who added the reaction
            reactor_name = str(payload.user_id)
            is_bot = False
            if payload.member:
                reactor_name = payload.member.display_name
                is_bot = payload.member.bot
            else:
                user = self.client.get_user(payload.user_id)
                if user is None:
                    try:
                        user = await self.client.fetch_user(payload.user_id)
                    except Exception:
                        user = None
                if user is not None:
                    reactor_name = user.display_name
                    is_bot = user.bot

            role_tag = "[APP/Agent]" if is_bot else "[Operator]"

            # Resolve the message that was reacted to
            target_desc = f"message_id={payload.message_id}"
            channel = self.client.get_channel(payload.channel_id)
            if channel:
                try:
                    target_msg = await channel.fetch_message(payload.message_id)
                    target_author = "your message" if target_msg.author == self.client.user else f"{target_msg.author.display_name}'s message"
                    target_text = self._expand_mentions(
                        target_msg.content or "",
                        getattr(target_msg, "mentions", None),
                        getattr(target_msg, "role_mentions", None),
                        getattr(target_msg, "guild", None) or getattr(channel, "guild", None),
                    )
                    snippet = target_text[:120].replace("\n", " ")
                    target_desc = f'{target_author} (message_id={payload.message_id}: "{snippet}")'
                except Exception:
                    pass

            event_str = f"[Via Discord | Reaction] {reactor_name} (<@{payload.user_id}>) {role_tag} reacted with {payload.emoji} to {target_desc}"
            print(f"[Discord Incoming] {event_str}")

            await self.agent.resume(event_str)

    def _resolve_library_attachment(self, attachment_library: str, attachment_path: str) -> str:
        """Resolves and validates an attachment path inside a configured library (with path-traversal protection)."""
        raw_libs = dict(self.config.get("file_reader", {}).get("libraries") or {})
        ws_dir = self.config.get("workspace", {}).get("workspace_dir")
        if ws_dir and "workspace" not in raw_libs:
            raw_libs["workspace"] = ws_dir

        aliases = {
            "ebooks": "ebook",
            "ebook": "ebooks",
            "pdfs": "pdf",
            "pdf": "pdfs",
            "discord_images": "discord_file",
            "discord_files": "discord_file",
            "discord_file": "discord_images",
            "shared": "workspace",
            "shared_workspace": "workspace",
        }

        lib_key = (attachment_library or "").strip()
        lower_lib_key = lib_key.lower()
        resolved_lib = None
        if lib_key in raw_libs:
            resolved_lib = lib_key
        else:
            for k in raw_libs:
                if k.lower() == lower_lib_key:
                    resolved_lib = k
                    break
            if resolved_lib is None and lower_lib_key in aliases and aliases[lower_lib_key] in raw_libs:
                resolved_lib = aliases[lower_lib_key]

        if not resolved_lib or not raw_libs.get(resolved_lib):
            raise ValueError(
                f"Library '{attachment_library}' is not configured. Available libraries: {list(raw_libs.keys())}"
            )

        base_dir = os.path.abspath(raw_libs[resolved_lib])
        clean_rel = (attachment_path or "").strip()
        if "[path: " in clean_rel and clean_rel.endswith("]"):
            clean_rel = clean_rel.split("[path: ", 1)[1][:-1].strip()

        container_ws_prefix = (
            self.config.get("workspace", {}).get("container_workdir", "/home/agent/workspace").rstrip("/") + "/"
        )
        if resolved_lib.lower() == "workspace" and clean_rel.startswith(container_ws_prefix):
            clean_rel = clean_rel[len(container_ws_prefix):]

        if lower_lib_key in ("shared", "shared_workspace") and not (
            clean_rel == "shared" or clean_rel.startswith("shared/")
        ):
            clean_rel = f"shared/{clean_rel.lstrip('/')}"

        safe_rel = clean_rel.lstrip(os.sep)
        if not safe_rel:
            raise ValueError("attachment_path must not be empty.")

        if resolved_lib.lower() == "workspace" and (safe_rel == "shared" or safe_rel.startswith("shared/")):
            ws_cfg = self.config.get("workspace", {})
            raw_shared = ws_cfg.get("shared_workspace_dir")
            if not raw_shared:
                if os.path.basename(os.path.dirname(base_dir)) == "test":
                    raw_shared = os.path.join(os.path.dirname(base_dir), "shared_workspace")
                else:
                    raw_shared = "data/shared/workspace"
            base_dir = os.path.abspath(raw_shared)
            safe_rel = safe_rel[len("shared"):].lstrip(os.sep)
            if not safe_rel:
                raise ValueError("attachment_path must reference a file inside shared/, not the directory itself.")

        abs_path = os.path.abspath(os.path.join(base_dir, safe_rel))
        if os.path.commonpath([base_dir, abs_path]) != base_dir:
            raise ValueError(f"Access denied: '{attachment_path}' is outside of library '{resolved_lib}'.")
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"Attachment '{attachment_path}' does not exist in library '{resolved_lib}'.")
        if not os.path.isfile(abs_path):
            raise ValueError(f"Attachment '{attachment_path}' in library '{resolved_lib}' is not a regular file.")
        return abs_path

    async def _on_send_to_operator(self, event_name: str, payload: dict):
        """Intercept explicit operator messages and publish via Discord if requested."""
        # Only process if intended for Discord or broadcast
        medium = payload.get("medium", "all").lower()
        if medium not in ["discord", "all"]:
            return
            
        msg_content = payload.get("message", "") or ""
        reply_to_raw = payload.get("reply_to_message_id", "")
        att_lib = (payload.get("attachment_library") or "").strip()
        att_path = (payload.get("attachment_path") or "").strip()

        abs_attachment_path = None
        if att_lib or att_path:
            if not att_lib or not att_path:
                payload["error"] = "Both 'attachment_library' and 'attachment_path' must be provided when attaching a file."
                return
            try:
                abs_attachment_path = self._resolve_library_attachment(att_lib, att_path)
            except Exception as e:
                payload["error"] = str(e)
                return

        if (msg_content or abs_attachment_path) and self.last_channel_id:
            try:
                channel = self.client.get_channel(self.last_channel_id)
                if channel:
                    reference = None
                    if reply_to_raw:
                        clean_id = str(reply_to_raw).replace("message_id=", "").strip()
                        if clean_id.isdigit():
                            reference = discord.MessageReference(
                                message_id=int(clean_id),
                                channel_id=channel.id,
                                fail_if_not_exists=False
                            )
                        else:
                            payload["error"] = f"Invalid reply_to_message_id '{reply_to_raw}'."
                            return

                    print(
                        f"[Discord] Sending message to channel {self.last_channel_id}"
                        + (f" (reply to {reply_to_raw})" if reference else "")
                        + (f" [attachment: {abs_attachment_path}]" if abs_attachment_path else "")
                    )
                    # Discord has a 2000 character limit per message.
                    chunks = [msg_content[i:i+1900] for i in range(0, len(msg_content), 1900)] if msg_content else [""]
                    first_sent = None
                    last_sent = None
                    for idx, chunk in enumerate(chunks):
                        send_kwargs = {}
                        if idx == 0 and reference is not None:
                            send_kwargs["reference"] = reference
                        if idx == 0 and abs_attachment_path is not None:
                            send_kwargs["file"] = discord.File(abs_attachment_path)
                        sent_msg = await channel.send(chunk if chunk else None, **send_kwargs)
                        if first_sent is None:
                            first_sent = sent_msg
                        last_sent = sent_msg
                        sent_id = getattr(sent_msg, "id", None)
                        if isinstance(sent_id, int) and sent_id > 0:
                            self._mark_processed(sent_id)
                    if first_sent is not None:
                        payload["sent_message_id"] = str(first_sent.id)
                    last_id = getattr(last_sent, "id", None)
                    if isinstance(last_id, int) and last_id > 0:
                        self._advance_last_seen_message_id(self.last_channel_id, last_id)
                    if abs_attachment_path is not None:
                        payload["attached_file"] = os.path.basename(abs_attachment_path)
                else:
                    err = f"Could not find channel {self.last_channel_id}"
                    print(f"[Discord Error] {err}")
                    payload["error"] = err
            except Exception as e:
                print(f"[Discord Error] Failed to send message: {e}")
                payload["error"] = str(e)

    async def _on_react_to_message(self, event_name: str, payload: dict):
        """Add an emoji reaction to a specific Discord message."""
        msg_id_raw = payload.get("message_id", "")
        emoji = payload.get("emoji", "")
        if not msg_id_raw or not emoji:
            payload["error"] = "Both message_id and emoji are required."
            return

        if not self.last_channel_id:
            payload["error"] = "No active Discord channel configured."
            return

        clean_id = str(msg_id_raw).replace("message_id=", "").strip()
        if not clean_id.isdigit():
            payload["error"] = f"Invalid message_id '{msg_id_raw}'."
            return

        try:
            channel = self.client.get_channel(self.last_channel_id)
            if not channel:
                payload["error"] = f"Could not find channel {self.last_channel_id}"
                return

            partial_msg = channel.get_partial_message(int(clean_id))
            await partial_msg.add_reaction(emoji)
            print(f"[Discord] Reacted with {emoji} to message {clean_id}")
            payload["status"] = f"Reacted with {emoji} to Discord message {clean_id}."
        except Exception as e:
            print(f"[Discord Error] Failed to add reaction: {e}")
            payload["error"] = str(e)

    async def start(self):
        """Connect to Discord."""
        if not self.token:
            print("[Discord] No bot_token found in config.toml. Discord adapter disabled.")
            return

        # Subscribe to the agent's explicit output and reaction requests
        self.agent.event_bus.subscribe("send_to_operator", self._on_send_to_operator)
        self.agent.event_bus.subscribe("react_to_message", self._on_react_to_message)
        
        print("[Discord] Connecting to Discord...")
        try:
            # We must use start() instead of run() because run() is blocking
            await self.client.start(self.token)
        except Exception as e:
            print(f"[Discord Error] {e}")
