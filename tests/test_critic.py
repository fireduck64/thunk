import os
import pytest
from src.utils.config import load_config
from src.components.critic import CriticComponent
from src.components.tasks import TaskQueueComponent


@pytest.mark.asyncio
async def test_critic_trigger_frequency():
    """Verifies CriticComponent tracks tool_executed events and flags needs_evaluation at the configured frequency."""
    critic = CriticComponent(frequency=3)
    assert not critic.needs_evaluation

    await critic.on_event("tool_executed", {"name": "read_next_chunk"})
    assert critic.action_count == 1
    assert not critic.needs_evaluation

    await critic.on_event("tool_executed", {"name": "read_next_chunk"})
    assert critic.action_count == 2
    assert not critic.needs_evaluation

    await critic.on_event("tool_executed", {"name": "read_next_chunk"})
    assert critic.action_count == 0
    assert critic.needs_evaluation


@pytest.mark.asyncio
async def test_critic_preserves_agent_last_usage_and_keeps_thinking_on():
    """
    Verifies CriticComponent._evaluate_progress() keeps thinking ON (does not pass extra_body={'think': False}),
    strips <think>...</think> from the feeling, and restores agent.last_usage & agent.last_finish_reason.
    """
    from types import SimpleNamespace
    from src.core.agent import AgentCore

    agent = AgentCore(thread_id="mind", provider="openai", model_name="gemma4:31b")
    critic = CriticComponent(frequency=1)
    agent.register_component(critic)

    agent.messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Working on lensing residuals."},
    ]
    prior_usage = {"prompt_tokens": 27400, "completion_tokens": 120, "cached_tokens": 25000}
    agent.last_usage = dict(prior_usage)
    agent.last_finish_reason = "tool_calls"

    captured_kwargs = []

    async def mock_critic_create(**kwargs):
        captured_kwargs.append(kwargs)

        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="<think>Evaluating recent turns...</think>I notice you have been making steady progress.",
                            tool_calls=None,
                        ),
                        finish_reason="stop",
                    )
                ],
                usage={"prompt_tokens": 900, "completion_tokens": 25, "thinking_tokens": 40},
            )

        return _gen()

    agent.client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=mock_critic_create))
    )

    await critic._evaluate_progress()

    assert len(captured_kwargs) == 1
    assert "extra_body" not in captured_kwargs[0]
    assert captured_kwargs[0]["max_tokens"] == 1536
    assert agent.messages[-1]["content"] == "[Internal Feeling]: I notice you have been making steady progress."
    # Verify agent.last_usage and agent.last_finish_reason were restored
    assert agent.last_usage == prior_usage
    assert agent.last_finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_critic_uses_agent_editable_prompts_critic_note_and_protects_reset(tmp_path):
    """
    Verifies:
    - StructuredNotesComponent seeds 'prompts/critic' with DEFAULT_CRITIC_PROMPT and resets on delete/rename.
    - CriticComponent mentions 'prompts/critic' in its system prompt addition.
    - Agent edits to 'prompts/critic' via put_note immediately govern CriticComponent._evaluate_progress(),
      automatically appending <transcript>...</transcript> (or substituting {transcript}),
      while preserving agent.last_reasoning and agent.debug_stream.
    """
    from types import SimpleNamespace
    from openai.types.chat.chat_completion_chunk import ChoiceDelta
    from src.components.notes import DEFAULT_CRITIC_PROMPT, StructuredNotesComponent
    from src.core.agent import AgentCore

    notes_db = str(tmp_path / "critic_notes.db")
    notes = StructuredNotesComponent(db_path=notes_db)
    assert notes.get_note("prompts/critic") == DEFAULT_CRITIC_PROMPT

    agent = AgentCore(thread_id="mind", provider="openai", model_name="qwen4:latest")
    agent.debug_stream = True
    agent.last_reasoning = "Prior main-turn reasoning that must not be clobbered."
    critic = CriticComponent(frequency=1)
    agent.register_component(notes)
    agent.register_component(critic)

    assert "prompts/critic" in critic.get_system_prompt_addition()

    # Agent tunes its own critic prompt!
    custom_critic = (
        "You are my jazz-age aesthetic conscience. Only warn me if I become boring or repetitive. "
        "Otherwise output NONE."
    )
    notes.put_note("prompts/critic", custom_critic)
    assert notes.get_note("prompts/critic") == custom_critic

    agent.messages = [
        {"role": "system", "content": "Sys"},
        {"role": "user", "content": "Exploring cosmic voids and toaster entropy."},
    ]

    sent_prompts = []

    async def mock_create(**kwargs):
        sent_prompts.append(kwargs["messages"][0]["content"])

        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=ChoiceDelta.model_validate({"reasoning": "Critic private thought"}),
                        finish_reason=None,
                    )
                ],
                usage=None,
            )
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=ChoiceDelta.model_validate({"content": "I notice a delightful creative momentum."}),
                        finish_reason="stop",
                    )
                ],
                usage={"prompt_tokens": 300, "completion_tokens": 12},
            )

        return _gen()

    agent.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))

    await critic._evaluate_progress()

    assert len(sent_prompts) == 1
    assert "jazz-age aesthetic conscience" in sent_prompts[0]
    assert "<transcript>\n[USER]: Exploring cosmic voids and toaster entropy.\n\n</transcript>" in sent_prompts[0]
    assert agent.messages[-1]["content"] == "[Internal Feeling]: I notice a delightful creative momentum."
    # Main-turn reasoning and debug_stream preserved intact
    assert agent.last_reasoning == "Prior main-turn reasoning that must not be clobbered."
    assert agent.debug_stream is True

    # Deleting 'prompts/critic' resets it back to DEFAULT_CRITIC_PROMPT
    reset_msg = notes.delete_note("prompts/critic")
    assert "reset to factory defaults" in reset_msg
    assert notes.get_note("prompts/critic") == DEFAULT_CRITIC_PROMPT


def test_task_queue_ids_and_delete():
    """Verifies TaskQueueComponent includes task IDs in list_tasks and supports delete_task(task_id)."""
    db_path = load_config()["tasks"]["db_path"]
    if os.path.exists(db_path):
        os.remove(db_path)

    tq = TaskQueueComponent(db_path=db_path)
    try:
        res1 = tq.add_task("Audit the clacks towers", priority=5)
        res2 = tq.add_task("Read Going Postal chapter 2", priority=10)
        assert "ID: 1" in res1
        assert "ID: 2" in res2

        listed = tq.list_tasks()
        assert "[ID: 2 | Priority 10] Read Going Postal chapter 2" in listed
        assert "[ID: 1 | Priority 5] Audit the clacks towers" in listed

        # Delete task 1 by ID
        del_res = tq.delete_task(1)
        assert "Deleted Task (ID: 1, Priority 5): Audit the clacks towers" in del_res

        # Deleting a non-existent task returns an error
        assert "not found" in tq.delete_task(999)

        # Only task 2 remains
        listed_after = tq.list_tasks()
        assert "ID: 1" not in listed_after
        assert "[ID: 2 | Priority 10] Read Going Postal chapter 2" in listed_after
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def test_discord_expand_user_and_role_mentions():
    """Verifies DiscordAdapter._expand_mentions expands user mentions (<@ID>, <@!ID>) and role mentions (<@&ID>)."""
    from src.adapters.discord_adapter import DiscordAdapter

    class DummyUser:
        def __init__(self, uid: int, display_name: str):
            self.id = uid
            self.display_name = display_name

    class DummyRoleTags:
        def __init__(self, bot_id: int = None):
            self.bot_id = bot_id

    class DummyRole:
        def __init__(self, rid: int, name: str, bot_id: int = None):
            self.id = rid
            self.name = name
            self.tags = DummyRoleTags(bot_id=bot_id)

    class DummyGuild:
        def __init__(self, roles_by_id: dict):
            self._roles = roles_by_id

        def get_role(self, rid: int):
            return self._roles.get(rid)

        def get_member(self, uid: int):
            return None

    class DummyAgent:
        name = "Thunk"

    adapter = DiscordAdapter(DummyAgent())
    self_user = DummyUser(1551318628543234190, "Thunk")
    wisp_user = DummyUser(1560498996789645402, "Wisp")
    adapter.client._connection.user = self_user

    thunk_role = DummyRole(1551396165621387286, "Thunk", bot_id=1551318628543234190)
    wisp_role = DummyRole(1560504734715088969, "Wisp", bot_id=1560498996789645402)
    stuffle_role = DummyRole(1560665089407979572, "Stuffleupagus")
    guild = DummyGuild({stuffle_role.id: stuffle_role})

    raw = (
        "Ok <@&1560504734715088969> and <@&1551396165621387286>, "
        "plus <@!1560498996789645402> and <@&1560665089407979572> April wants to know if you could see her artwork."
    )
    expanded = adapter._expand_mentions(
        raw,
        mentions=[wisp_user],
        role_mentions=[wisp_role, thunk_role],
        guild=guild,
    )

    assert "@Wisp (<@&1560504734715088969>)" in expanded
    assert "@Thunk (you, <@&1551396165621387286>)" in expanded
    assert "@Wisp (<@1560498996789645402>)" in expanded
    assert "@Stuffleupagus (<@&1560665089407979572>)" in expanded


@pytest.mark.asyncio
async def test_x_agent_id_headers(monkeypatch, tmp_path):
    """Verifies X-Agent-ID and X-Cache-Scope: stateless headers on stateless LLM/embedding calls while keeping AgentCore stateful."""
    import requests
    from src.core.agent import AgentCore
    from src.components.subconscious import SubconsciousRecallComponent
    from src.components.spreading_activation import SpreadingActivationComponent
    from src.components.executive_assistant import ExecutiveAssistantComponent
    from src.components.memory_gardener import MemoryGardenerComponent
    from src.components.belief_graph import BeliefArchivist
    from src.components.tiered import TieredMemoryComponent
    from src.components.vector_memory import VectorMemoryComponent
    from src.components.knowledge import KnowledgeBaseComponent
    from src.tools.ingest import get_embedding as ingest_get_embedding
    from src.tools.query import get_embedding as query_get_embedding

    agent = AgentCore()
    assert agent.client.default_headers.get("X-Agent-ID") == f"{agent.name}-main-core"
    assert "X-Cache-Scope" not in agent.client.default_headers

    reader_agent = AgentCore(thread_id="reader")
    assert reader_agent.client.default_headers.get("X-Agent-ID") == f"{reader_agent.name}-reader-core"
    assert "X-Cache-Scope" not in reader_agent.client.default_headers

    sub = SubconsciousRecallComponent(thread_id="social")
    assert sub.client.default_headers.get("X-Agent-ID") == f"{agent.name}-social-subconscious"
    assert sub.client.default_headers.get("X-Cache-Scope") == "stateless"

    sa = SpreadingActivationComponent(persist=False, thread_id="reader")
    assert sa.client.default_headers.get("X-Agent-ID") == f"{agent.name}-reader-spreading_activation"
    assert sa.client.default_headers.get("X-Cache-Scope") == "stateless"

    ea = ExecutiveAssistantComponent(thread_id="mind", enabled=True)
    assert ea.client.default_headers.get("X-Agent-ID") == f"{agent.name}-mind-executive_assistant"
    assert ea.client.default_headers.get("X-Cache-Scope") == "stateless"

    mg = MemoryGardenerComponent(thread_id="mind")
    assert mg.client.default_headers.get("X-Agent-ID") == f"{agent.name}-mind-memory_gardener"
    assert mg.client.default_headers.get("X-Cache-Scope") == "stateless"

    arch = BeliefArchivist(db_path=str(tmp_path / "arch.db"), provider="openai", api_url="http://localhost:11450/v1")
    assert arch.client.default_headers.get("X-Agent-ID") == f"{agent.name.lower()}-belief-archivist"
    assert arch.client.default_headers.get("X-Cache-Scope") == "stateless"

    # Critic & TieredMemory extra_headers check
    captured_critic_kwargs = {}

    class DummyMsg:
        content = "I notice steady progress."

    class DummyCompletions:
        async def create(self, **kwargs):
            captured_critic_kwargs.update(kwargs)
            return "stream"

    critic = CriticComponent(frequency=1)
    reader_agent.register_component(critic)
    reader_agent.messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    monkeypatch.setattr(reader_agent.client.chat, "completions", DummyCompletions())

    async def mock_acc(s):
        return DummyMsg()

    reader_agent._accumulate_stream = mock_acc
    await critic._evaluate_progress()
    assert captured_critic_kwargs.get("extra_headers") == {
        "X-Agent-ID": f"{reader_agent.name}-reader-critic",
        "X-Cache-Scope": "stateless",
    }

    class FastTok:
        def encode(self, t):
            return (t or "").split()

        def decode(self, toks):
            return " ".join(toks)

    mem_db = str(tmp_path / "mem_hdr.db")
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="reader", tokenizer=FastTok())
    try:
        mem.low_watermark = 2
        reader_agent.messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "one two three four five six seven eight"},
        ]
        captured_critic_kwargs.clear()
        await mem._compress_memory(reader_agent)
        assert captured_critic_kwargs.get("extra_headers") == {
            "X-Agent-ID": f"{reader_agent.name}-reader-memory",
            "X-Cache-Scope": "stateless",
        }
    finally:
        mem._lock_file.close()

    # Embeddings requests.post headers check across components and CLI tools
    captured_headers = []

    class DummyResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embedding": [0.1] * 768}

    def fake_post(url, json=None, headers=None, **kwargs):
        captured_headers.append(dict(headers or {}))
        return DummyResp()

    monkeypatch.setattr(requests, "post", fake_post)
    monkeypatch.setattr(VectorMemoryComponent, "_ensure_collection", lambda self: None)

    vm = VectorMemoryComponent(collection_name="test_agent_memory", thread_id="worker")
    vm._get_embedding("hello")
    assert captured_headers[-1].get("X-Agent-ID") == f"{agent.name}-worker-vector_memory"
    assert captured_headers[-1].get("X-Cache-Scope") == "stateless"

    kb = KnowledgeBaseComponent(thread_id="reader")
    kb._get_embedding("world")
    assert captured_headers[-1].get("X-Agent-ID") == f"{agent.name}-reader-knowledge"
    assert captured_headers[-1].get("X-Cache-Scope") == "stateless"

    ingest_get_embedding("chunk", "http://localhost:11450/api/embeddings", "nomic-embed-text", "", agent_name=agent.name)
    assert captured_headers[-1].get("X-Agent-ID") == f"{agent.name}-main-ingest"
    assert captured_headers[-1].get("X-Cache-Scope") == "stateless"

    query_get_embedding("search", "http://localhost:11450/api/embeddings", "nomic-embed-text", "", agent_name=agent.name)
    assert captured_headers[-1].get("X-Agent-ID") == f"{agent.name}-main-query"
    assert captured_headers[-1].get("X-Cache-Scope") == "stateless"


@pytest.mark.asyncio
async def test_mqtt_direct_messaging_system_inbox_and_presence():
    """Verifies MQTT system inbox, JSON DM wrapper + retained-until-consumed clearing, and +/agent/presence discovery."""
    import json
    from src.core.agent import AgentCore
    from src.components.system import SystemComponent
    from src.adapters.mqtt import MQTTAdapter

    agent = AgentCore()
    sys_comp = SystemComponent()
    agent.register_component(sys_comp)
    mqtt_adapter = MQTTAdapter(agent)
    agent.event_bus.subscribe("send_to_operator", mqtt_adapter._on_send_to_operator)

    published = []

    class DummyMqttClient:
        async def publish(self, topic, payload, qos=0, retain=False):
            published.append((topic, payload, qos, retain))

    mqtt_adapter.client = DummyMqttClient()

    # 1. Sending via mqtt without recipient returns an error
    err_res = await sys_comp.send_message("Hello?", medium="mqtt")
    assert "Recipient is required" in err_res
    assert len(published) == 0

    # 2. Sending via mqtt with recipient wraps JSON {"sender", "text"} with qos=1, retain=False to <recipient>/agent/dm
    ok_res = await sys_comp.send_message("Meet at the tower", medium="mqtt", recipient="Wisp")
    assert "Direct message sent successfully via mqtt to 'Wisp' (wisp/agent/dm)" in ok_res
    assert len(published) == 1
    topic, payload_bytes, qos, retain = published[0]
    assert topic == "wisp/agent/dm"
    assert qos == 1
    assert retain is False
    assert json.loads(payload_bytes.decode("utf-8")) == {
        "sender": agent.name,
        "text": "Meet at the tower",
    }

    # 3. Presence discovery populates list_mqtt_agents
    await mqtt_adapter._handle_message(
        "stuffleupagus/agent/presence",
        json.dumps({"agent": "Stuffleupagus", "status": "online", "dm_topic": "stuffleupagus/agent/dm"}),
        retain=True,
    )
    agents_list = sys_comp.list_mqtt_agents()
    assert "Stuffleupagus (recipient='stuffleupagus', status=online, dm_topic='stuffleupagus/agent/dm')" in agents_list

    # 4. Incoming DM resumes agent with formatted DM without publishing a retained clear
    published.clear()
    await mqtt_adapter._handle_message(
        mqtt_adapter.dm_topic,
        json.dumps({"sender": "Wisp", "text": "The clacks are live!"}),
        retain=False,
    )
    assert published == []
    inbox_msg = await agent.inbox.get()
    assert inbox_msg == "[Via MQTT | DM from Wisp] The clacks are live!"

    # Empty payload on dm_topic is ignored
    await mqtt_adapter._handle_message(mqtt_adapter.dm_topic, "", retain=False)
    assert agent.inbox.empty()

    # 5. Incoming unformatted system inbox message wakes agent as [Via MQTT | System]
    published.clear()
    await mqtt_adapter._handle_message(mqtt_adapter.inbox_topic, "clock notification\nFri Oct 23", retain=False)
    assert published == []
    sys_msg = await agent.inbox.get()
    assert sys_msg == "[Via MQTT | System] clock notification\nFri Oct 23"


def test_mqtt_chat_script_helpers_and_cli():
    """Verifies scripts/mqtt-chat.py presence/DM payload builders, topic resolution, and CLI flags."""
    import importlib.util
    import json
    import os
    import subprocess
    import sys

    script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "scripts", "mqtt-chat.py"))
    spec = importlib.util.spec_from_file_location("mqtt_chat", script_path)
    mqtt_chat = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mqtt_chat)

    pres = json.loads(mqtt_chat.build_presence_payload("Sombus", "online", "sombus/agent/dm").decode("utf-8"))
    assert pres == {"agent": "Sombus", "status": "online", "dm_topic": "sombus/agent/dm"}

    dm = json.loads(mqtt_chat.build_dm_payload("Sombus", "Hello Thunk!").decode("utf-8"))
    assert dm == {"sender": "Sombus", "text": "Hello Thunk!"}

    known = {"wisp": {"agent": "Wisp", "status": "online", "dm_topic": "custom/wisp/dm"}}
    assert mqtt_chat.resolve_recipient_dm_topic("@Wisp", known) == "custom/wisp/dm"
    assert mqtt_chat.resolve_recipient_dm_topic("Thunk", known) == "thunk/agent/dm"

    help_out = subprocess.check_output([sys.executable, script_path, "--help"], text=True)
    assert "--user" in help_out
    assert "--recipient" in help_out
    assert "--file" in help_out


@pytest.mark.asyncio
async def test_mqtt_multimedia_inbound_and_outbound(tmp_path):
    """Verifies inbound and outbound base64 multimedia MQTT messages (file_mime_type, file_bytes, filename)."""
    import base64
    import io
    import json
    from PIL import Image
    from src.core.agent import AgentCore
    from src.components.system import SystemComponent
    from src.adapters.mqtt import MQTTAdapter

    agent = AgentCore()
    sys_comp = SystemComponent()
    agent.register_component(sys_comp)
    mqtt_adapter = MQTTAdapter(agent)
    mqtt_adapter.images_dir = str(tmp_path / "mqtt_images")
    agent.event_bus.subscribe("send_to_operator", mqtt_adapter._on_send_to_operator)

    published = []

    class DummyMqttClient:
        async def publish(self, topic, payload, qos=0, retain=False):
            published.append((topic, payload, qos, retain))

    mqtt_adapter.client = DummyMqttClient()

    # 1. Inbound DM with PNG image attachment (file_mime_type='image/png', file_bytes=base64)
    buf = io.BytesIO()
    Image.new("RGB", (600, 400), (180, 60, 90)).save(buf, format="PNG")
    png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    await mqtt_adapter._handle_message(
        mqtt_adapter.dm_topic,
        json.dumps(
            {
                "sender": "fireduck",
                "text": "Look at this sensor plot.",
                "filename": "sensor_plot.png",
                "file_mime_type": "image/png",
                "file_bytes": png_b64,
            }
        ),
        retain=False,
    )

    queued_item = await agent.inbox.get()
    assert isinstance(queued_item, dict)
    assert "[Via MQTT | DM from fireduck] Look at this sensor plot." in queued_item["content"]
    assert "[Attached Image: 'sensor_plot.png' (600x400px, type: image/png" in queued_item["content"]
    assert len(queued_item["images"]) == 1
    assert queued_item["images"][0].startswith("data:image/jpeg;base64,")

    # 2. Inbound system inbox JSON with text attachment
    txt_b64 = base64.b64encode(b"Telemetry line 1\nTelemetry line 2\n").decode("ascii")
    await mqtt_adapter._handle_message(
        mqtt_adapter.inbox_topic,
        json.dumps(
            {
                "text": "Daily telemetry report attached.",
                "filename": "telemetry.txt",
                "file_mime_type": "text/plain",
                "file_bytes": txt_b64,
            }
        ),
        retain=False,
    )
    sys_item = await agent.inbox.get()
    assert "[Via MQTT | System] Daily telemetry report attached." in sys_item
    assert "[Attached File: 'telemetry.txt' (type: text/plain" in sys_item

    # 3. Outbound send_message via mqtt with attachment_library and attachment_path
    ws_dir = mqtt_adapter.config["file_reader"]["libraries"]["workspace"]
    os.makedirs(ws_dir, exist_ok=True)
    out_img_path = os.path.join(ws_dir, "mqtt_out_chart.png")
    with open(out_img_path, "wb") as f:
        f.write(buf.getvalue())

    try:
        send_res = await sys_comp.send_message(
            "Sharing chart with Wisp",
            medium="mqtt",
            recipient="wisp",
            attachment_library="workspace",
            attachment_path="mqtt_out_chart.png",
        )
        assert "Direct message sent successfully via mqtt to 'wisp' (wisp/agent/dm, attached='mqtt_out_chart.png')" in send_res
        assert len(published) == 1
        topic, payload_bytes, qos, retain = published[0]
        assert topic == "wisp/agent/dm"
        sent_obj = json.loads(payload_bytes.decode("utf-8"))
        assert sent_obj["sender"] == agent.name
        assert sent_obj["text"] == "Sharing chart with Wisp"
        assert sent_obj["filename"] == "mqtt_out_chart.png"
        assert sent_obj["file_mime_type"] == "image/png"
        assert sent_obj["file_bytes"] == png_b64
    finally:
        if os.path.exists(out_img_path):
            os.remove(out_img_path)


@pytest.mark.asyncio
async def test_speaker_component_speak_tool(monkeypatch):
    """Verifies SpeakerComponent.speak POSTs {'voice_id', 'msg'} and checks for HTTP 200."""
    import json
    import httpx
    from src.core.agent import AgentCore
    from src.components.speaker import SpeakerComponent

    captured_requests = []

    class DummyResponse:
        def __init__(self, status_code=200, text="Cool"):
            self.status_code = status_code
            self.text = text
            self.content = text.encode("utf-8")

    next_status = {"code": 200}

    class DummyAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            return False

        async def post(self, url, json=None, **kwargs):
            captured_requests.append((url, json))
            return DummyResponse(status_code=next_status["code"], text="Cool" if next_status["code"] == 200 else "Fail")

    monkeypatch.setattr(httpx, "AsyncClient", DummyAsyncClient)

    agent = AgentCore()
    speaker = SpeakerComponent(
        api_url="http://ogog.1209k.com:13233/api/v1/say",
        voice_id="NOpBlnGInO9m6vDvFkFC",
    )
    agent.register_component(speaker)
    agent._build_tools()

    # 1. Successful speak call (including 'msg' alias normalization via execute_tool)
    res_ok = await agent.execute_tool("speak", json.dumps({"msg": "The kettle is boiling."}))
    assert "Spoke out loud on room speakers" in res_ok
    assert captured_requests[-1] == (
        "http://ogog.1209k.com:13233/api/v1/say",
        {"voice_id": "NOpBlnGInO9m6vDvFkFC", "msg": "The kettle is boiling."},
    )

    # 2. Non-200 HTTP response returns an error
    next_status["code"] = 500
    res_err = await speaker.speak("Hello room")
    assert "HTTP 500" in res_err







