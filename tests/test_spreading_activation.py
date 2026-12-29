import os
import sqlite3
import pytest
from src.utils.config import load_config
from src.core.agent import AgentCore
from src.components.subconscious import SubconsciousRecallComponent
from src.components.spreading_activation import SpreadingActivationComponent, Layer1Item


@pytest.fixture(autouse=True)
def cleanup_layer_1_pool_table():
    db_path = load_config()["memory"]["db_path"]
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        try:
            with conn:
                conn.execute("DROP TABLE IF EXISTS layer_1_pool")
        finally:
            conn.close()
    yield
    if os.path.exists(db_path):
        conn = sqlite3.connect(db_path)
        try:
            with conn:
                conn.execute("DROP TABLE IF EXISTS layer_1_pool")
        finally:
            conn.close()


class DummyVectorMemory:
    """Mock VectorMemoryComponent returning programmable raw search hits and recording fetch_count."""
    def __init__(self, batches=None):
        self.batches = list(batches or [])
        self.requested_limits = []

    def search_semantic_memory_raw(self, query: str, num_results: int = 8):
        self.requested_limits.append(num_results)
        if self.batches:
            batch = self.batches.pop(0)
            return batch[:num_results]
        return []


@pytest.mark.asyncio
async def test_cold_start_vacuum_filling_and_steady_state_fetch():
    """
    1. Cold-start vacuum filling: when pool is empty (0 items), fetch_count == layer_1_pool_size + layer_0_promotion_count.
    2. Steady-state fetch: when pool is full (32 items), fetch_count == layer_0_promotion_count.
    """
    sa = SpreadingActivationComponent(layer_1_pool_size=32, layer_0_promotion_count=8)
    assert sa.compute_fetch_count() == 40

    # Fill 32 items on turn 1 (all scores >= min_similarity=0.65)
    initial_batch = [
        {"id": f"mem-{i}", "content": f"Memory content {i}", "metadata": {}, "score": 0.95 - (i * 0.005)}
        for i in range(40)
    ]
    second_batch = [
        {"id": f"mem-new-{i}", "content": f"New memory {i}", "metadata": {}, "score": 0.85}
        for i in range(8)
    ]
    dummy_vm = DummyVectorMemory(batches=[initial_batch, second_batch])
    sa.internal_memory_components = [dummy_vm]

    async def mock_synthesize(msg: str, raw: str) -> str:
        return "* Distilled point."

    sa._synthesize_memories = mock_synthesize

    # Turn 1: Cold start (0 items in pool -> requests 32 + 8 = 40)
    payload_1 = {"content": "First user turn"}
    await sa.on_event("before_user_message_added", payload_1)
    assert dummy_vm.requested_limits[0] == 40
    assert len(sa.layer_1_pool) == 32
    assert payload_1["content"].startswith("[Subconscious Recall Triggered by below message:]")

    # Turn 2: Pool is full (32 items -> requests max(0 + 8, 8 * 2) = 16)
    assert sa.compute_fetch_count() == 16
    payload_2 = {"content": "Second user turn"}
    await sa.on_event("before_user_message_added", payload_2)
    assert dummy_vm.requested_limits[1] == 16
    assert len(sa.layer_1_pool) == 32


def test_spreading_activation_reinforcement():
    """
    3. Spreading activation reinforcement:
    When an item already in Layer-1 is returned by a subsequent vector query,
    its hits increments, its age resets to 0, and its priority (hits / (age + 1))
    increases above single-hit items.
    """
    sa = SpreadingActivationComponent(layer_1_pool_size=8, layer_0_promotion_count=4)

    # Turn 1: Insert mem-a and mem-b
    sa._age_pool()
    sa._merge_and_reinforce([
        {"id": "mem-a", "content": "Alpha concept", "metadata": {}, "score": 0.70},
        {"id": "mem-b", "content": "Beta concept", "metadata": {}, "score": 0.80},
    ])
    assert sa.layer_1_pool["mem-a"].hits == 1
    assert sa.layer_1_pool["mem-a"].age == 0
    assert sa.layer_1_pool["mem-a"].priority == 1.0

    # Turn 2: Age pool, then hit mem-a again along with brand-new mem-c
    sa._age_pool()
    assert sa.layer_1_pool["mem-a"].age == 1
    assert sa.layer_1_pool["mem-b"].age == 1
    assert sa.layer_1_pool["mem-b"].priority == 0.5

    sa._merge_and_reinforce([
        {"id": "mem-a", "content": "Alpha concept", "metadata": {}, "score": 0.75},
        {"id": "mem-c", "content": "Gamma concept", "metadata": {}, "score": 0.90},
    ])

    item_a = sa.layer_1_pool["mem-a"]
    item_b = sa.layer_1_pool["mem-b"]
    item_c = sa.layer_1_pool["mem-c"]

    assert item_a.hits == 2
    assert item_a.age == 0
    assert item_a.last_similarity == 0.75
    assert item_a.priority == 2.0

    assert item_c.hits == 1
    assert item_c.age == 0
    assert item_c.priority == 1.0

    # Reinforced item_a has higher priority than single-hit item_c and aged item_b
    assert item_a.priority > item_c.priority > item_b.priority


def test_aging_and_competitive_eviction():
    """
    4. Aging and competitive eviction:
    Unhit items increment age each turn, lowering their priority, and are evicted
    when new items push the pool past layer_1_pool_size.
    """
    sa = SpreadingActivationComponent(layer_1_pool_size=4, layer_0_promotion_count=2)

    # Seed pool with 4 items
    sa._merge_and_reinforce([
        {"id": "cold-1", "content": "Cold 1", "metadata": {}, "score": 0.60},
        {"id": "cold-2", "content": "Cold 2", "metadata": {}, "score": 0.65},
        {"id": "warm-1", "content": "Warm 1", "metadata": {}, "score": 0.70},
        {"id": "warm-2", "content": "Warm 2", "metadata": {}, "score": 0.75},
    ])
    assert len(sa.layer_1_pool) == 4

    # Next turn: age pool (all age=1, priority=0.5), reinforce warm-1 and add 2 fresh items (fresh-1, fresh-2)
    sa._age_pool()
    sa._merge_and_reinforce([
        {"id": "warm-1", "content": "Warm 1", "metadata": {}, "score": 0.72},  # hits=2, age=0, priority=2.0
        {"id": "fresh-1", "content": "Fresh 1", "metadata": {}, "score": 0.80},  # hits=1, age=0, priority=1.0
        {"id": "fresh-2", "content": "Fresh 2", "metadata": {}, "score": 0.85},  # hits=1, age=0, priority=1.0
    ])
    sa._evict_pool()

    assert len(sa.layer_1_pool) == 4
    # Retained: warm-1 (prio 2.0), fresh-2 (prio 1.0, sim 0.85), fresh-1 (prio 1.0, sim 0.80),
    # and warm-2 (prio 0.5, sim 0.75) beats cold-1 (0.60) and cold-2 (0.65)
    assert set(sa.layer_1_pool.keys()) == {"warm-1", "fresh-2", "fresh-1", "warm-2"}
    assert "cold-1" not in sa.layer_1_pool
    assert "cold-2" not in sa.layer_1_pool


@pytest.mark.asyncio
async def test_split_slate_promotion_and_refractory_reset():
    """
    5. Split-slate promotion & refractory reset:
    Promoted items include both multi-hit items (hits > 1) and immediate similarity matches,
    and promoted items have their hits reset to 1 and age reset to 0 after promotion.
    """
    sa = SpreadingActivationComponent(layer_1_pool_size=10, layer_0_promotion_count=4)

    # Populate pool directly with 2 recurring multi-hit items (lower similarity, higher hits)
    # and 4 single-hit items (higher immediate similarity)
    sa.layer_1_pool = {
        "rec-1": Layer1Item(id="rec-1", content="Recurring memory 1", hits=3, age=0, last_similarity=0.55),
        "rec-2": Layer1Item(id="rec-2", content="Recurring memory 2", hits=2, age=0, last_similarity=0.50),
        "imm-1": Layer1Item(id="imm-1", content="Immediate memory 1", hits=1, age=0, last_similarity=0.95),
        "imm-2": Layer1Item(id="imm-2", content="Immediate memory 2", hits=1, age=0, last_similarity=0.92),
        "imm-3": Layer1Item(id="imm-3", content="Immediate memory 3", hits=1, age=0, last_similarity=0.89),
        "imm-4": Layer1Item(id="imm-4", content="Immediate memory 4", hits=1, age=0, last_similarity=0.40),
    }

    promoted, recurring_ids = sa._select_promotion_slate()
    promoted_ids = [item.id for item in promoted]

    # Group A takes up to 4 // 2 = 2 recurring items: rec-1, rec-2
    # Group B takes remaining 2 highest-similarity items: imm-1, imm-2
    assert promoted_ids == ["rec-1", "rec-2", "imm-1", "imm-2"]
    assert recurring_ids == {"rec-1", "rec-2"}

    # Verify formatting notes recurring vs immediate
    formatted = sa._format_promoted_candidates(promoted, recurring_ids)
    assert "[Recurring Cross-Turn Connection | hits=3" in formatted
    assert "[Immediate Associative Match | hits=1" in formatted

    # Apply refractory cooldown and verify hits reset to 1 and age reset to 0
    sa._apply_refractory_cooldown(promoted)
    assert sa.layer_1_pool["rec-1"].hits == 1
    assert sa.layer_1_pool["rec-1"].age == 0
    assert sa.layer_1_pool["rec-2"].hits == 1
    assert sa.layer_1_pool["rec-2"].age == 0


def test_mutual_exclusion_between_subconscious_and_spreading_activation():
    """Verifies AgentCore refuses to register both SubconsciousRecallComponent and SpreadingActivationComponent."""
    agent = AgentCore()
    agent.register_component(SpreadingActivationComponent())
    with pytest.raises(ValueError, match="mutually exclusive"):
        agent.register_component(SubconsciousRecallComponent())


@pytest.mark.asyncio
async def test_layer_1_pool_sqlite_persistence_and_reload():
    """Verifies layer_1_pool is saved to SQLite after turns and restored on component initialization."""
    sa1 = SpreadingActivationComponent(layer_1_pool_size=8, layer_0_promotion_count=2)
    batch = [
        {"id": "sql-1", "content": "Persisted memory alpha", "metadata": {"timestamp": "2026-10-20T00:00:00Z"}, "score": 0.91},
        {"id": "sql-2", "content": "Persisted memory beta", "metadata": {"timestamp": "2026-10-20T00:00:00Z"}, "score": 0.82},
        {"id": "sql-3", "content": "Persisted memory gamma", "metadata": {"timestamp": "2026-10-20T00:00:00Z"}, "score": 0.73},
    ]
    sa1.internal_memory_components = [DummyVectorMemory(batches=[batch])]

    async def mock_synthesize(msg: str, raw: str) -> str:
        return "* Alpha and Beta recalled."

    sa1._synthesize_memories = mock_synthesize
    await sa1.on_event("before_user_message_added", {"content": "Check SQLite persistence"})

    # Query SQLite directly
    conn = sqlite3.connect(sa1.db_path)
    try:
        rows = conn.execute(
            "SELECT id, hits, age, round(last_similarity, 2), content FROM layer_1_pool ORDER BY last_similarity DESC"
        ).fetchall()
        assert len(rows) == 3
        assert rows[0][0] == "sql-1"
        assert rows[0][4] == "Persisted memory alpha"
    finally:
        conn.close()

    # Re-instantiate component and verify it restores all 3 items from SQLite
    sa2 = SpreadingActivationComponent(layer_1_pool_size=8, layer_0_promotion_count=2)
    assert set(sa2.layer_1_pool.keys()) == {"sql-1", "sql-2", "sql-3"}
    assert sa2.layer_1_pool["sql-1"].content == "Persisted memory alpha"


@pytest.mark.asyncio
async def test_memory_gardener_notes_fts_and_garden_migrate(tmp_path):
    """Verifies MemoryGardenerComponent (fast path & LLM path), StructuredNotesComponent FTS5/multi-keyword search, and scripts/garden_migrate.py."""
    from src.components.memory_gardener import MemoryGardenerComponent
    from src.components.notes import StructuredNotesComponent

    # 1. Test candidate snippet cap at 1,200 chars in SpreadingActivationComponent
    sa = SpreadingActivationComponent(
        layer_1_pool_size=8,
        layer_0_promotion_count=2,
        db_path=str(tmp_path / "gardener_test.db"),
        persist=True,
        thread_id="mind",
    )
    long_text = "A" * 2000
    sa.layer_1_pool["id_long"] = Layer1Item(id="id_long", content=long_text, hits=2, age=0, last_similarity=0.9)
    formatted = sa._format_promoted_candidates([sa.layer_1_pool["id_long"]], {"id_long"})
    assert "...[truncated]..." in formatted
    assert "A" * 1300 not in formatted

    # 2. Test MemoryGardenerComponent Fast Path (sim >= 0.95) and LLM Path (0.88 <= sim < 0.95)
    sa.layer_1_pool = {
        "m1": Layer1Item(id="m1", content="Short version of thought", hits=2, age=1, last_similarity=0.9),
        "m2": Layer1Item(id="m2", content="Longer more detailed version of the exact same thought", hits=1, age=0, last_similarity=0.88),
        "m3": Layer1Item(id="m3", content="Overlapping note A on Cosmere", hits=1, age=2, last_similarity=0.85),
        "m4": Layer1Item(id="m4", content="Overlapping note B on Cosmere", hits=2, age=1, last_similarity=0.84),
    }
    sa._save_pool_to_db()

    class MockVectorComp:
        def __init__(self):
            self.deleted = []
            self.upserted = []

        def find_neighbors_by_id(self, point_id: str, top_k: int = 5, score_threshold: float = 0.88):
            if point_id == "m1":
                return [{"id": "m2", "content": "Longer more detailed version of the exact same thought", "score": 0.99}]
            if point_id == "m4":
                return [{"id": "m3", "content": "Overlapping note A on Cosmere", "score": 0.96}]
            return []

        def upsert_point(self, point_id: str, content: str, metadata=None):
            self.upserted.append((point_id, content))

        def delete_points(self, point_ids):
            self.deleted.extend(point_ids)

    mock_vc = MockVectorComp()
    gardener = MemoryGardenerComponent(
        thread_id="mind",
        spreading_comp=sa,
        vector_comp=mock_vc,
    )

    # Pass 1: Fast path merges m1 + m2 without LLM call
    res1 = await gardener.run_gardening_pass()
    assert res1["status"] == "fast_merged"
    assert res1["target_id"] == "m1"
    assert res1["deleted_ids"] == ["m2"]
    assert "m2" not in sa.layer_1_pool
    assert sa.layer_1_pool["m1"].content == "Longer more detailed version of the exact same thought"
    assert sa.layer_1_pool["m1"].hits == 3  # max(2, 1) + 1
    assert sa.layer_1_pool["m1"].groomed_at > 0

    # Pass 2: LLM path merges m4 + m3 via mocked _ask_llm_to_merge (even at 0.96 < 0.985)
    async def mock_ask_llm(target, neighbors, span):
        return {"should_merge": True, "merged_content": "Merged Cosmere synthesis (A + B)"}

    gardener._ask_llm_to_merge = mock_ask_llm
    res2 = await gardener.run_gardening_pass()
    assert res2["status"] == "llm_merged"
    assert res2["target_id"] == "m4"
    assert "m3" not in sa.layer_1_pool
    assert sa.layer_1_pool["m4"].content == "Merged Cosmere synthesis (A + B)"
    assert sa.layer_1_pool["m4"].hits == 3  # 2 + 1

    # Pass 3: When layer_1_pool has no ungroomed candidates, fall back to rolling Qdrant scroll + stamp groomed_at
    class ScrollQdrantClient:
        def __init__(self):
            self.set_payload_calls = []

        def scroll(self, collection_name, offset=None, limit=10, with_payload=True, with_vectors=False):
            from types import SimpleNamespace

            pts = [
                SimpleNamespace(
                    id="qdrant_pt_1",
                    payload={"text": "Scrolled memory from Qdrant collection", "groomed_at": 0},
                )
            ]
            return pts, "next_page_token_123"

        def set_payload(self, collection_name, payload, points):
            self.set_payload_calls.append((collection_name, payload, points))

    mock_vc._client = ScrollQdrantClient()
    mock_vc.collection_name = "agent_memory"
    res3 = await gardener.run_gardening_pass()
    assert res3["status"] == "clean"
    assert res3["target_id"] == "qdrant_pt_1"
    assert gardener._qdrant_scroll_offset == "next_page_token_123"
    assert len(mock_vc._client.set_payload_calls) == 1
    assert mock_vc._client.set_payload_calls[0][2] == ["qdrant_pt_1"]
    assert mock_vc._client.set_payload_calls[0][1]["groomed_at"] > 0

    # 3. Test StructuredNotesComponent multi-keyword search + contextual snippet
    notes = StructuredNotesComponent(db_path=str(tmp_path / "notes_fts.db"))
    notes.put_note("books/earthsea/ged", "Sparrowhawk (Ged) confronted the shadow on the Dry Land with Cob.")
    notes.put_note("physics/amaterasu", "Ultra-high-energy cosmic ray 244 EeV pointing toward the Local Void.")
    search_out = notes.execute_search("Ged Cob Dry Land")
    assert "books/earthsea/ged" in search_out
    assert "Sparrowhawk" in search_out

    # 4. Test scripts/garden_migrate.py (migrate_agent_memory)
    import importlib.util

    spec = importlib.util.spec_from_file_location("garden_migrate", "scripts/garden_migrate.py")
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)

    class FakePoint:
        def __init__(self, pid, text, vec, ts="2026-10-27T00:00:00Z"):
            self.id = pid
            self.payload = {"text": text, "timestamp": ts}
            self.vector = vec

    class FakeQdrant:
        def __init__(self, points):
            self.points = list(points)
            self.deleted_ids = []
            self.tagged_ids = []

        def scroll(self, collection_name, limit=250, offset=None, with_payload=True, with_vectors=True):
            if offset is not None:
                return [], None
            return self.points, None

        def delete(self, collection_name, points_selector):
            self.deleted_ids.extend(points_selector.points)

        def set_payload(self, collection_name, payload, points):
            self.tagged_ids.extend(points)

    fake_q = FakeQdrant(
        [
            FakePoint("cmb-1", "Consolidated Memory Block:\nSummary: old", [1.0, 0.0, 0.0]),
            FakePoint("delib-1", "Shorter deliberate insight", [0.0, 1.0, 0.0]),
            FakePoint("delib-2", "Longer and richer deliberate insight on the same vector", [0.0, 0.99, 0.05]),
            FakePoint("delib-3", "Orthogonal distinct deliberate insight", [0.0, 0.0, 1.0]),
        ]
    )
    backup_file = str(tmp_path / "backup.jsonl")
    stats = mig_mod.migrate_agent_memory(
        client=fake_q,
        collection_name="test_agent_memory",
        sqlite_db_path=str(tmp_path / "gardener_test.db"),
        backup_path=backup_file,
        dedup_threshold=0.92,
        dry_run=False,
    )
    assert stats["total_before"] == 4
    assert stats["consolidated_purged"] == 1
    assert stats["deliberate_duplicates_purged"] == 1
    assert stats["surviving_deliberate"] == 2
    assert set(fake_q.deleted_ids) == {"cmb-1", "delib-1"}
    assert set(fake_q.tagged_ids) == {"delib-2", "delib-3"}


@pytest.mark.asyncio
async def test_spreading_activation_decouples_notes_and_gardener_evicts_invalid_or_deleted_ids(tmp_path):
    """
    Regression test for MemoryGardener 400 Bad Request wedge:
    1. SpreadingActivationComponent wires exclusively to VectorMemoryComponent (ignoring StructuredNotesComponent).
    2. Legacy 16-char 'notes_or_text' hashes in SQLite layer_1_pool are auto-purged on _load_pool_from_db().
    3. VectorMemoryComponent.inspect_neighbors_by_id() rejects non-Qdrant point IDs without calling QdrantClient.retrieve(),
       and MemoryGardenerComponent evicts both invalid IDs and deleted Qdrant UUIDs across threads instead of wedging on groomed_at=0.
    """
    import json
    import uuid
    from types import SimpleNamespace
    from src.components.memory_gardener import MemoryGardenerComponent
    from src.components.notes import StructuredNotesComponent
    from src.components.vector_memory import VectorMemoryComponent, is_valid_qdrant_point_id

    valid_uuid_1 = str(uuid.uuid4())
    valid_uuid_deleted = str(uuid.uuid4())
    bad_hex16 = "fe2b0aed7abb43e2"

    assert is_valid_qdrant_point_id(valid_uuid_1) is True
    assert is_valid_qdrant_point_id(42) is True
    assert is_valid_qdrant_point_id("123456") is True
    assert is_valid_qdrant_point_id(bad_hex16) is False
    assert is_valid_qdrant_point_id("not-a-uuid") is False

    db_path = str(tmp_path / "decouple_test.db")

    # Seed SQLite layer_1_pool directly with a legacy 16-char note blob + valid UUIDs across mind & social
    sa_seed = SpreadingActivationComponent(db_path=db_path, persist=True, thread_id="mind")
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO layer_1_pool (thread_id, id, content, metadata, hits, age, last_similarity, groomed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "mind",
                    bad_hex16,
                    "Note 'nvr/2026-11-28/carport':\n2026-11-28: Crabshack Carport detected a person",
                    json.dumps({"source": "notes_or_text"}),
                    3,
                    0,
                    0.5,
                    0,
                ),
            )
            conn.execute(
                """
                INSERT INTO layer_1_pool (thread_id, id, content, metadata, hits, age, last_similarity, groomed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "mind",
                    valid_uuid_deleted,
                    "Deleted ghost memory",
                    json.dumps({"timestamp": "2026-12-01T00:00:00Z"}),
                    2,
                    0,
                    0.8,
                    0,
                ),
            )
            conn.execute(
                """
                INSERT INTO layer_1_pool (thread_id, id, content, metadata, hits, age, last_similarity, groomed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "social",
                    valid_uuid_deleted,
                    "Deleted ghost memory in sibling thread",
                    json.dumps({"timestamp": "2026-12-01T00:00:00Z"}),
                    1,
                    0,
                    0.75,
                    0,
                ),
            )
            conn.execute(
                """
                INSERT INTO layer_1_pool (thread_id, id, content, metadata, hits, age, last_similarity, groomed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "mind",
                    valid_uuid_1,
                    "Surviving real Qdrant memory",
                    json.dumps({"timestamp": "2026-12-20T00:00:00Z"}),
                    1,
                    0,
                    0.9,
                    0,
                ),
            )
    finally:
        conn.close()

    # Reloading SpreadingActivationComponent purges the legacy 16-char note blob immediately from mind's pool & SQLite
    sa_mind = SpreadingActivationComponent(db_path=db_path, persist=True, thread_id="mind")
    assert bad_hex16 not in sa_mind.layer_1_pool
    assert set(sa_mind.layer_1_pool.keys()) == {valid_uuid_deleted, valid_uuid_1}

    # Verify agent_started wires ONLY VectorMemoryComponent, skipping StructuredNotesComponent
    notes_comp = StructuredNotesComponent(db_path=str(tmp_path / "notes.db"))
    vm = VectorMemoryComponent.__new__(VectorMemoryComponent)
    vm.collection = "test_col"
    retrieve_calls = []

    class StrictQdrantClient:
        def retrieve(self, collection_name, ids, with_payload=True, with_vectors=True):
            for pid in ids:
                # Real Qdrant throws 400 if handed a 16-char non-UUID hex hash
                uuid.UUID(str(pid))
                retrieve_calls.append(str(pid))
            if str(ids[0]) == valid_uuid_1:
                return [SimpleNamespace(id=valid_uuid_1, vector=[1.0, 0.0], payload={"text": "Surviving real Qdrant memory"})]
            return []  # valid_uuid_deleted no longer exists in Qdrant

        def search(self, collection_name, query_vector, limit=6, score_threshold=0.88):
            return [SimpleNamespace(id=valid_uuid_1, score=1.0, payload={"text": "Surviving real Qdrant memory"})]

        def set_payload(self, collection_name, payload, points):
            for pid in points:
                uuid.UUID(str(pid))

    vm._client = StrictQdrantClient()

    agent = AgentCore(thread_id="mind")
    agent.register_component(sa_mind)
    agent.register_component(notes_comp)
    agent.register_component(vm)
    await sa_mind.on_event("agent_started", {})
    assert sa_mind.internal_memory_components == [vm]

    # Even if an invalid ID sneaks into layer_1_pool at runtime, MemoryGardener purges it without calling Qdrant retrieve()
    sa_mind.layer_1_pool["bad_runtime_id"] = Layer1Item(
        id="bad_runtime_id",
        content="Stray non-Qdrant item",
        hits=5,
        age=0,
        last_similarity=0.99,
    )

    gardener = MemoryGardenerComponent(thread_id="mind", spreading_comp=sa_mind, vector_comp=vm)

    # Pass 1: purges 'bad_runtime_id', inspects higher-priority 'valid_uuid_deleted', sees it missing from Qdrant,
    # and evicts 'valid_uuid_deleted' from BOTH mind and social in SQLite!
    res_deleted = await gardener.run_gardening_pass()
    assert "bad_runtime_id" not in sa_mind.layer_1_pool
    assert "bad_runtime_id" not in retrieve_calls
    assert res_deleted == {"status": "evicted_missing", "target_id": valid_uuid_deleted}
    assert valid_uuid_deleted not in sa_mind.layer_1_pool

    conn = sqlite3.connect(db_path)
    try:
        remaining_db_rows = conn.execute("SELECT thread_id, id FROM layer_1_pool").fetchall()
    finally:
        conn.close()
    assert remaining_db_rows == [("mind", valid_uuid_1)]

    # Pass 2: cleanly grooms 'valid_uuid_1' with zero errors
    res_clean = await gardener.run_gardening_pass()
    assert res_clean == {"status": "clean", "target_id": valid_uuid_1}
    assert sa_mind.layer_1_pool[valid_uuid_1].groomed_at > 0


@pytest.mark.asyncio
async def test_filter_recall_synthesis_drops_incoming_self_echo_and_pseudo_none():
    """
    Verifies filter_recall_synthesis and SpreadingActivationComponent._synthesize_memories:
    - Drops bullets that merely summarize/paraphrase <incoming_message> without adding net-new memory facts.
    - Catches markdown-wrapped NONE and chatty 'No candidate memories are genuinely relevant' refusals.
    - Retains genuine associative recall bullets grounded in <candidate_memories>.
    """
    from types import SimpleNamespace
    from src.components.subconscious import filter_recall_synthesis

    incoming = (
        "[Via Discord | message_id=1584364433633968260] Wisp says: "
        "And we return to the Silver Silence! Visual palate cleanser: bleached world, "
        "charcoal pines, blinding white snow across the Crabshack Deck."
    )
    raw_memories = (
        "--- Candidate 1 [Recurring Cross-Turn Connection | hits=3, priority=1.500, similarity=0.710, saved=2026-12-01] ---\n"
        "Crabshack is fireduck's country house and primary data center with backup generator and fiber internet.\n\n"
        "--- Candidate 2 [Immediate Associative Match | hits=1, priority=1.000, similarity=0.620, saved=2026-11-18] ---\n"
        "In DCC3, Katia's 98% accurate gnoll shift failed to trigger Interdiction Cart sensors."
    )

    # 1. Pure incoming self-echo -> completely filtered to empty string (no recall injected!)
    pure_echo = (
        "- Silver Silence.\n"
        "- Visual palate cleanser: bleached world, charcoal pines, blinding white snow.\n"
        "- Frames from the Crabshack Deck."
    )
    assert filter_recall_synthesis(pure_echo, incoming, raw_memories) == ""

    # 2. Mixed output (1 self-echo bullet + 1 genuine memory bullet) -> keeps ONLY the genuine memory bullet!
    mixed = (
        "- Visual palate cleanser: bleached world, charcoal pines, blinding white snow.\n"
        "- Crabshack is fireduck's country house and primary data center with backup generator and fiber internet."
    )
    filtered_mixed = filter_recall_synthesis(mixed, incoming, raw_memories)
    assert "Visual palate cleanser" not in filtered_mixed
    assert "primary data center with backup generator" in filtered_mixed

    # 3. Chatty pseudo-NONE variants -> empty string
    assert filter_recall_synthesis("**NONE**", incoming, raw_memories) == ""
    assert filter_recall_synthesis("* NONE.", incoming, raw_memories) == ""
    assert (
        filter_recall_synthesis(
            "No candidate memories are genuinely relevant to the incoming message.",
            incoming,
            raw_memories,
        )
        == ""
    )

    # 4. End-to-end check through SpreadingActivationComponent._synthesize_memories
    sa = SpreadingActivationComponent(persist=False, thread_id="social")

    async def mock_create(**kwargs):
        async def _gen():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content=pure_echo))],
                usage={"prompt_tokens": 180, "completion_tokens": 28},
            )

        return _gen()

    sa.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=mock_create)))
    out = await sa._synthesize_memories(incoming, raw_memories)
    assert out == ""


@pytest.mark.asyncio
async def test_spreading_activation_burst_resilience_skips_low_similarity_noise():
    """
    Verifies high-rate random disruption resilience:
    - Qdrant matches below `min_similarity` (default 0.65) are ignored during Layer-1 intake.
    - When a burst of unrelated disruptions arrives with zero matches >= `min_similarity`,
      existing Layer-1 working items do NOT age, do NOT lose hits via refractory cooldown,
      and do NOT trigger unnecessary helper LLM synthesis calls.
    """
    sa = SpreadingActivationComponent(
        layer_1_pool_size=8,
        layer_0_promotion_count=1,
        min_similarity=0.65,
        persist=False,
        thread_id="social",
    )

    synth_calls = []

    async def mock_synth(msg: str, raw: str) -> str:
        synth_calls.append((msg, raw))
        return "- Recalled active lensing thread."

    sa._synthesize_memories = mock_synth

    # Turn 1: Meaningful message hits 2 memories >= 0.65 and 1 low-score hub (0.58 < 0.65)
    turn1_hits = [
        {"id": "uuid-active-1", "content": "RXJ1131 oblate lens model", "metadata": {}, "score": 0.84},
        {"id": "uuid-active-2", "content": "Abell 2744 quadrupole residual", "metadata": {}, "score": 0.72},
        {"id": "uuid-noise-hub", "content": "Generic DCC3 summary", "metadata": {}, "score": 0.58},
    ]
    # Burst of 5 random disruptions with only low-similarity hits (< 0.65)
    noise_batches = [
        [{"id": "uuid-noise-hub", "content": "Generic DCC3 summary", "metadata": {}, "score": 0.61}]
        for _ in range(5)
    ]
    # Turn 7: Follow-up on RXJ1131 reinforces uuid-active-1 to hits=2
    turn7_hits = [
        {"id": "uuid-active-1", "content": "RXJ1131 oblate lens model", "metadata": {}, "score": 0.86},
    ]

    sa.internal_memory_components = [DummyVectorMemory(batches=[turn1_hits] + noise_batches + [turn7_hits])]

    await sa.on_event("before_user_message_added", {"content": "Check RXJ1131 and Abell 2744 residuals"})
    assert set(sa.layer_1_pool.keys()) == {"uuid-active-1", "uuid-active-2"}
    assert "uuid-noise-hub" not in sa.layer_1_pool
    assert len(synth_calls) == 1

    # Fire 5 unrelated high-rate disruptions in a row
    for i in range(5):
        p = {"content": f"[Via MQTT | System] Random disruption #{i}"}
        await sa.on_event("before_user_message_added", p)
        assert p["content"] == f"[Via MQTT | System] Random disruption #{i}"

    # Pool did NOT age during the 5 low-similarity disruptions, and 0 extra LLM synthesis calls ran!
    assert len(synth_calls) == 1
    assert sa.layer_1_pool["uuid-active-1"].age == 0
    assert sa.layer_1_pool["uuid-active-2"].age == 0

    # Follow-up message ages pool by 1 and reinforces uuid-active-1 normally
    await sa.on_event("before_user_message_added", {"content": "Back to RXJ1131 kinematics"})
    assert len(synth_calls) == 2
    assert sa.layer_1_pool["uuid-active-2"].age == 1


@pytest.mark.asyncio
async def test_memory_gardener_grooms_two_candidates_per_scheduled_pass():
    """
    Verifies MemoryGardenerComponent defaults to `candidates_per_pass = 2` on scheduled passes,
    buffers Qdrant scroll pages so remaining ungroomed points aren't dropped, and skips points
    that were merged/deleted by the first candidate in the batch.
    """
    from types import SimpleNamespace
    from src.components.memory_gardener import MemoryGardenerComponent

    class _BatchQdrantClient:
        def __init__(self):
            self.scroll_calls = 0
            self.stamped = []

        def scroll(self, collection_name, offset=None, limit=10, with_payload=True, with_vectors=False):
            self.scroll_calls += 1
            pts = [
                SimpleNamespace(id="11111111-1111-4111-8111-111111111111", payload={"text": "First memory", "groomed_at": 0}),
                SimpleNamespace(id="22222222-2222-4222-8222-222222222222", payload={"text": "Exact clone of first memory", "groomed_at": 0}),
                SimpleNamespace(id="33333333-3333-4333-8333-333333333333", payload={"text": "Distinct third memory", "groomed_at": 0}),
            ]
            return pts, None

        def set_payload(self, collection_name, payload, points):
            self.stamped.extend(points)

    class _BatchVecComp:
        def __init__(self):
            self._client = _BatchQdrantClient()
            self.collection_name = "agent_memory"
            self.deleted = []

        def inspect_neighbors_by_id(self, point_id, top_k=5, score_threshold=0.88):
            if point_id == "11111111-1111-4111-8111-111111111111":
                return True, [
                    {
                        "id": "22222222-2222-4222-8222-222222222222",
                        "content": "Exact clone of first memory",
                        "score": 0.992,
                    }
                ]
            return True, []

        def upsert_point(self, point_id, content, metadata=None):
            pass

        def delete_points(self, point_ids):
            self.deleted.extend(point_ids)

    vc = _BatchVecComp()
    gardener = MemoryGardenerComponent(
        tool_interval=2,
        min_interval_sec=0.0,
        thread_id="mind",
        vector_comp=vc,
    )
    assert gardener.candidates_per_pass == 2

    await gardener.on_event("tool_executed", {})
    await gardener.on_event("tool_executed", {})
    assert gardener.pending_garden is True

    await gardener.on_event("before_llm_call", {})
    assert gardener.pending_garden is False
    # Candidate 1 fast-merged & deleted 2222..., and Candidate 2 skipped deleted 2222... and groomed 3333... from the same scroll page!
    assert vc.deleted == ["22222222-2222-4222-8222-222222222222"]
    assert "33333333-3333-4333-8333-333333333333" in vc._client.stamped
    assert vc._client.scroll_calls == 1






