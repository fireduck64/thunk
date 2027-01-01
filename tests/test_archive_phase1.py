import json
import sqlite3
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from src.components.belief_graph import BeliefArchivist, BeliefGraphComponent
from src.components.executive_assistant import ExecutiveAssistantComponent
from src.components.global_search import GlobalSearchComponent
from src.components.notes import StructuredNotesComponent
from src.components.skills import SkillComponent
from src.components.spreading_activation import Layer1Item, SpreadingActivationComponent
from src.components.tasks import TaskQueueComponent
from src.components.tiered import TieredMemoryComponent
from src.components.vector_memory import VectorMemoryComponent
from src.components.workspace import WorkspaceComponent
from src.core.agent import AgentCore


def _fast_tok():
    return SimpleNamespace(
        encode=lambda s: (s or "").split(),
        decode=lambda toks: " ".join(toks),
    )


@pytest.mark.asyncio
async def test_read_archive_and_scroll_archive_head_tail_cursors_per_thread(tmp_path):
    db_path = str(tmp_path / "memory.db")
    mind_agent = AgentCore(thread_id="mind")
    social_agent = AgentCore(thread_id="social")

    mind_mem = TieredMemoryComponent(db_path=db_path, thread_id="mind", tokenizer=_fast_tok())
    social_mem = TieredMemoryComponent(db_path=db_path, thread_id="social", tokenizer=_fast_tok())
    mind_agent.register_component(mind_mem)
    social_agent.register_component(social_mem)
    mind_agent._build_tools()
    social_agent._build_tools()

    try:
        # Seed 25 interleaved rows across mind and social with known UTC timestamps and tool_calls
        conn = sqlite3.connect(db_path)
        inserted_ids: List[int] = []
        with conn:
            for i in range(1, 26):
                tid = "mind" if i % 2 == 1 else "social"
                ts = f"2026-12-28 22:{i:02d}:00"
                if i == 12:
                    role = "assistant"
                    content = "[Tool Calls Requested]"
                    tcs = json.dumps(
                        [
                            {
                                "id": "tc_cuda",
                                "name": "send_message",
                                "arguments": json.dumps(
                                    {"message": "Hit a weird CUDA out-of-memory failure on spark!"}
                                ),
                            }
                        ]
                    )
                    name = None
                elif i == 13:
                    role = "user"
                    content = "[System Clock] 2026-12-28 22:13"  # Should be skipped by reader!
                    tcs = None
                    name = None
                else:
                    role = "user" if i % 3 == 0 else "assistant"
                    content = f"Entry number {i} on {tid}"
                    tcs = None
                    name = None

                cur = conn.execute(
                    """
                    INSERT INTO archival_log (thread_id, role, content, timestamp, tool_calls, name)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (tid, role, content, ts, tcs, name),
                )
                inserted_ids.append(int(cur.lastrowid))
        conn.close()

        anchor_12 = inserted_ids[11]  # Entry #12 (22:12:00 UTC = 14:12:00 PST)

        # 1. Open window around log_id on `mind` (before=2, after=2 across all threads)
        win_out = await mind_agent.execute_tool(
            "read_archive",
            json.dumps({"log_id": f"#{anchor_12}", "before": 2, "after": 2}),
        )
        assert f"Anchored on log #{anchor_12}" in win_out
        assert "Hit a weird CUDA out-of-memory failure on spark!" in win_out
        assert "[Tool Calls Requested]" not in win_out
        assert "[System Clock]" not in win_out

        # Entry 13 was a [System Clock] row skipped in SQL, so after=2 returned 2 full substantive entries (14 & 15) -> head=10, tail=15
        assert mind_mem.archive_reader.head_id == inserted_ids[9]
        assert mind_mem.archive_reader.tail_id == inserted_ids[14]

        # `social`'s archive cursor is still completely untouched (None, None)!
        assert social_mem.archive_reader.head_id is None
        assert social_mem.archive_reader.tail_id is None
        err_no_cursor = await social_agent.execute_tool("scroll_archive", "{}")
        assert "Call `read_archive" in err_no_cursor

        # 2. Scroll OLDER (backward in time from head) on `mind`
        older_out = await mind_agent.execute_tool(
            "scroll_archive",
            json.dumps({"direction": "older", "count": 3}),
        )
        assert "paged OLDER" in older_out
        assert f"[#{inserted_ids[6]} |" in older_out  # Entry 7
        assert f"[#{inserted_ids[8]} |" in older_out  # Entry 9
        # Rendered chronologically oldest -> newest
        assert older_out.index(f"[#{inserted_ids[6]} |") < older_out.index(f"[#{inserted_ids[8]} |")
        assert mind_mem.archive_reader.head_id == inserted_ids[6]
        assert mind_mem.archive_reader.tail_id == inserted_ids[14]  # Tail preserved!

        # 3. Scroll NEWER (forward in time from tail) on `mind`
        newer_out = await mind_agent.execute_tool(
            "scroll_archive",
            json.dumps({"direction": "forward", "count": 4}),
        )
        assert "paged NEWER" in newer_out
        assert f"[#{inserted_ids[18]} |" in newer_out  # Entry 19
        assert mind_mem.archive_reader.head_id == inserted_ids[6]  # Head preserved!
        assert mind_mem.archive_reader.tail_id == inserted_ids[18]

        # 4. Seek by PST timestamp on `social` (14:12:00 PST == 22:12:00 UTC -> lands on Entry #12!)
        ts_out = await social_agent.execute_tool(
            "read_archive",
            json.dumps({"timestamp": "2026-12-28 14:12:00 PST", "before": 1, "after": 1}),
        )
        assert f"Anchored at #{anchor_12}" in ts_out
        assert "CUDA out-of-memory failure" in ts_out

        # 5. Seek by keyword `search` + `thread` filter
        search_out = await social_agent.execute_tool(
            "read_archive",
            json.dumps({"search": "CUDA spark", "thread": "social", "before": 1, "after": 1}),
        )
        assert f"match #{anchor_12}" in search_out
        assert "Entry number 11 on mind" not in search_out  # Filtered to thread='social'
    finally:
        mind_mem._lock_file.close()
        social_mem._lock_file.close()


@pytest.mark.asyncio
async def test_provenance_log_ids_stored_and_cited_across_notes_dossiers_vectors_and_beliefs(tmp_path):
    mem_db = str(tmp_path / "memory.db")
    notes_db = str(tmp_path / "notes.db")

    agent = AgentCore(thread_id="mind")
    mem = TieredMemoryComponent(db_path=mem_db, thread_id="mind", tokenizer=_fast_tok())
    notes = StructuredNotesComponent(db_path=notes_db)
    beliefs = BeliefGraphComponent(db_path=mem_db, thread_id="mind", enabled=True)
    ea = ExecutiveAssistantComponent(
        enabled=True,
        thread_id="mind",
        notes_comp=notes,
        memory_comp=mem,
        belief_comp=beliefs,
        audit_log_path=str(tmp_path / "ea.jsonl"),
    )

    # Mock VectorMemoryComponent client + embedding to avoid external Qdrant/Ollama calls
    vm = VectorMemoryComponent(thread_id="mind")
    upserted_points: List[Any] = []

    class _FakeQdrant:
        def search(self, collection_name, query_vector, limit=3, score_threshold=None):
            if score_threshold is not None:
                return []
            return [
                SimpleNamespace(
                    id=pt.id,
                    payload=pt.payload,
                    score=0.934,
                )
                for pt in upserted_points[:limit]
            ]

        def upsert(self, collection_name, points):
            upserted_points.extend(points)

        def scroll(self, collection_name, limit=10, offset=0, with_payload=True, with_vectors=False):
            return upserted_points[:limit], None

    vm._client = _FakeQdrant()
    vm._get_embedding = lambda text: [0.1, 0.2, 0.3, 0.4]

    agent.register_component(mem)
    agent.register_component(notes)
    agent.register_component(beliefs)
    agent.register_component(ea)
    agent.register_component(vm)
    agent._build_tools()

    try:
        agent.messages = [{"role": "system", "content": "sys"}]
        await agent.add_message("user", "fireduck confirmed broken.git is our writable shared repo.")
        user_log_id = agent.messages[-1]["_db_id"]
        assert isinstance(user_log_id, int) and user_log_id > 0

        await agent.add_message("assistant", "Recording note, semantic memory, and belief now.")
        turn1_log_id = agent.messages[-1]["_db_id"]
        assert turn1_log_id > user_log_id

        # 1. StructuredNotesComponent: records created_log_id & updated_log_id, cited in execute_search()
        await agent.execute_tool(
            "put_note",
            json.dumps({"key": "infra/shared_git", "value": "Use broken.git on spark-git for shared code."}),
        )
        all_n = {n["key"]: n for n in notes.get_all_notes()}
        assert all_n["infra/shared_git"]["created_log_id"] == turn1_log_id
        assert all_n["infra/shared_git"]["updated_log_id"] == turn1_log_id

        # Overwrite on a later turn -> created_log_id stays turn1_log_id, updated_log_id advances to turn2_log_id!
        await agent.add_message("assistant", "Updating note with SSH URL.")
        turn2_log_id = agent.messages[-1]["_db_id"]
        await agent.execute_tool(
            "put_note",
            json.dumps({"key": "infra/shared_git", "value": "Use ssh://git@spark-git/home/git/broken.git."}),
        )
        all_n2 = {n["key"]: n for n in notes.get_all_notes()}
        assert all_n2["infra/shared_git"]["created_log_id"] == turn1_log_id
        assert all_n2["infra/shared_git"]["updated_log_id"] == turn2_log_id
        search_txt = notes.execute_search("broken.git")
        assert f"(log #{turn2_log_id})" in search_txt

        # 2. VectorMemoryComponent + SpreadingActivationComponent: stores archival_log_id in payload & cites it
        await agent.execute_tool(
            "save_semantic_memory",
            json.dumps({"content": "Lola wrote Hello thunk + wisp on a cardboard box."}),
        )
        assert len(upserted_points) == 1
        assert upserted_points[0].payload["archival_log_id"] == turn2_log_id
        sem_search_out = vm.search_semantic_memory("cardboard box")
        assert f"log #{turn2_log_id}" in sem_search_out
        sem_dump_out = vm.dump_semantic_memory()
        assert f"log #{turn2_log_id}" in sem_dump_out

        sa = SpreadingActivationComponent(persist=False, thread_id="mind")
        item = Layer1Item(
            id=str(upserted_points[0].id),
            content=upserted_points[0].payload["text"],
            metadata=dict(upserted_points[0].payload),
            hits=2,
        )
        cand_block = sa._format_promoted_candidates([item], {item.id})
        assert f"log #{turn2_log_id}" in cand_block

        # 3. BeliefGraphComponent: record_belief stores source_log_id in belief_inbox & Worldview cites evidence_refs
        await agent.execute_tool(
            "record_belief",
            json.dumps(
                {
                    "claim": "broken.git is the only writable shared git repository.",
                    "stance": "held",
                    "reason": "Stated directly by operator fireduck.",
                }
            ),
        )
        conn = sqlite3.connect(mem_db)
        inbox_row = conn.execute("SELECT id, source_log_id FROM belief_inbox").fetchone()
        conn.close()
        assert inbox_row[1] == turn2_log_id

        archivist = BeliefArchivist(db_path=mem_db, graph=beliefs, client=SimpleNamespace())
        prompt_preview = archivist._build_user_prompt(
            [(inbox_row[0], "mind", "broken.git is writable", "held", "fireduck", "2027-01-01", turn2_log_id)],
            [],
            [],
        )
        assert f"source_log_id={turn2_log_id}" in prompt_preview

        bid = beliefs.upsert_belief(
            claim="broken.git is the only writable shared git repository.",
            epistemic_bucket="verified_fact",
            status="active",
            confidence=0.99,
            evidence_refs=[user_log_id, turn2_log_id],
        )
        spidered = beliefs.spider_beliefs("broken.git writable repository", record_access=False)
        assert any(b["id"] == bid for b in spidered)
        wv_block = beliefs.format_worldview_block(spidered)
        assert f"(log #{user_log_id}, #{turn2_log_id})" in wv_block

        # 4. ExecutiveAssistantComponent filing: stamps evicted log ID range onto dossier bullets + updated_log_id
        async def _mock_ea_create(**kwargs):
            msgs = kwargs["messages"]
            if "OUTPUT FORMAT (STRICT JSON ONLY)" in msgs[0]["content"]:
                body = json.dumps(
                    {
                        "updates": [
                            {
                                "key": "assistant/topics/git_repos",
                                "summary": "Shared git repository rules",
                                "new_points": ["- broken.git is the shared writable repo"],
                            }
                        ]
                    }
                )
            else:
                body = "[]"
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=body), finish_reason="stop")]
            )

        ea.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_mock_ea_create))
        )
        filed = await ea._handle_messages_evicted({"messages": agent.messages[1:]})
        assert filed == ["assistant/topics/git_repos"]
        dossier_text = notes.get_note("assistant/topics/git_repos")
        assert f"(log #{user_log_id}..#{turn2_log_id})" in dossier_text
        all_n3 = {n["key"]: n for n in notes.get_all_notes()}
        assert all_n3["assistant/topics/git_repos"]["updated_log_id"] == turn2_log_id
    finally:
        mem._lock_file.close()


def test_read_only_tools_filtering_across_components(tmp_path):
    mem = TieredMemoryComponent(db_path=str(tmp_path / "m.db"), thread_id="mind", tokenizer=_fast_tok())
    notes = StructuredNotesComponent(db_path=str(tmp_path / "n.db"))
    tasks = TaskQueueComponent(db_path=str(tmp_path / "t.db"))
    skills = SkillComponent(skills_dir=str(tmp_path / "skills"))
    gs = GlobalSearchComponent()
    ws = WorkspaceComponent(
        workspace_dir=str(tmp_path / "ws"),
        mind_ro_dir=str(tmp_path / "mind_ro"),
        live_db_path=str(tmp_path / "m.db"),
    )
    vm = VectorMemoryComponent(thread_id="mind")
    bg = BeliefGraphComponent(db_path=str(tmp_path / "m.db"), enabled=True)

    try:
        ro_names = {
            fn.__name__
            for comp in (mem, notes, tasks, skills, gs, ws, vm, bg)
            for fn in comp.get_read_only_tools()
        }
        assert ro_names == {
            "read_archive",
            "scroll_archive",
            "list_note_keys",
            "get_note",
            "list_tasks",
            "list_skills",
            "load_skill",
            "global_search",
            "read_workspace_file",
            "list_workspace_files",
            "dump_semantic_memory",
        }
        # Mutating tools are strictly excluded
        for write_tool in (
            "put_note",
            "delete_note",
            "rename_note",
            "add_task",
            "pop_highest_priority_task",
            "delete_task",
            "save_skill",
            "delete_skill",
            "run_workspace_command",
            "write_workspace_file",
            "save_semantic_memory",
            "record_belief",
        ):
            assert write_tool not in ro_names
    finally:
        mem._lock_file.close()
