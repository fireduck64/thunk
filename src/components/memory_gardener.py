import json
import re
import time
from typing import Any, Dict, List, Optional
from openai import AsyncOpenAI

from src.components.base import BaseComponent
from src.components.vector_memory import is_valid_qdrant_point_id
from src.utils.config import load_config
from src.utils.metrics import MetricSpan, count_tokens, extract_chunk_usage, infer_exec_location


class MemoryGardenerComponent(BaseComponent):
    """
    Homeostatic Background Gardener (Daemon 1: 'The Clutter Merger').
    Driven by `layer_1_pool` in SpreadingActivationComponent (zero O(N^2) scans).
    Uses the lightweight subconscious model (gemma4:e2b) to consolidate near-duplicate
    semantic memories in Qdrant and heal split activation votes in Layer-1.
    """

    def __init__(
        self,
        tool_interval: int = 20,
        min_interval_sec: float = 900.0,
        candidates_per_pass: int = 2,
        thread_id: str = "mind",
        spreading_comp: Any = None,
        vector_comp: Any = None,
    ):
        self.config = load_config()
        self.agent_name = self.config.get("agent", {}).get("name", "Thunk")
        self.thread_id = (thread_id or "mind").strip() or "mind"

        sub_cfg = self.config.get("subconscious", {})
        gardener_cfg = self.config.get("memory_gardener", {})
        llm_cfg = self.config.get("llm", {})

        self.api_url = (
            gardener_cfg.get("api_url")
            or sub_cfg.get("api_url")
            or llm_cfg.get("api_url")
        )
        self.api_key = (
            gardener_cfg.get("api_key")
            or sub_cfg.get("api_key")
            or llm_cfg.get("api_key")
            or "ollama"
        )
        self.model_name = (
            gardener_cfg.get("model_name")
            or sub_cfg.get("model_name", "gemma4:e2b")
        )
        self.max_output_tokens = int(
            gardener_cfg.get("max_output_tokens")
            or sub_cfg.get("max_output_tokens", 2048)
        )
        self.tool_interval = int(
            gardener_cfg.get("tool_interval", tool_interval)
        )
        self.min_interval_sec = float(
            gardener_cfg.get("min_interval_sec", min_interval_sec)
        )
        self.candidates_per_pass = max(
            1,
            int(gardener_cfg.get("candidates_per_pass", candidates_per_pass)),
        )

        self.client = AsyncOpenAI(
            base_url=self.api_url,
            api_key=self.api_key,
            default_headers={
                "X-Agent-ID": f"{self.agent_name}-{self.thread_id}-memory_gardener",
                "X-Cache-Scope": "stateless",
            },
            timeout=None,
        )

        self.spreading_comp = spreading_comp
        self.vector_comp = vector_comp
        self.tool_counter = 0
        self.last_run_ts = 0.0
        self.pending_garden = False
        self._qdrant_scroll_offset: Optional[Any] = None
        self._scroll_buffer: List[Any] = []
        self._recently_deleted_ids: set[str] = set()

    def _discover_components(self) -> None:
        agent_obj = getattr(self, "agent", None)
        if not agent_obj:
            return
        for comp in getattr(agent_obj, "components", []):
            cname = comp.__class__.__name__
            if cname == "SpreadingActivationComponent" and self.spreading_comp is None:
                self.spreading_comp = comp
            elif cname == "VectorMemoryComponent" and self.vector_comp is None:
                self.vector_comp = comp

    async def on_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if event_name == "agent_started":
            self._discover_components()
        elif event_name == "tool_executed":
            self.tool_counter += 1
            now = time.time()
            if (
                self.tool_counter >= self.tool_interval
                and (now - self.last_run_ts) >= self.min_interval_sec
            ):
                self.tool_counter = 0
                self.pending_garden = True
        elif event_name == "before_llm_call":
            if self.pending_garden:
                self.pending_garden = False
                self.last_run_ts = time.time()
                try:
                    await self.run_gardening_batch()
                except Exception as e:
                    print(f"[MemoryGardener:{self.thread_id}] Warning during gardening pass: {e}")

    def _requires_qdrant_point_ids(self) -> bool:
        return bool(self.vector_comp and hasattr(self.vector_comp, "inspect_neighbors_by_id"))

    def _is_non_vector_pool_item(self, item: Any) -> bool:
        meta = getattr(item, "metadata", None)
        if isinstance(meta, dict) and meta.get("source") == "notes_or_text":
            return True
        sid = str(getattr(item, "id", "") or "").strip()
        content = str(getattr(item, "content", "") or "")
        if (
            len(sid) == 16
            and all(c in "0123456789abcdef" for c in sid)
            and content.lstrip().startswith("Note '")
        ):
            return True
        if self._requires_qdrant_point_ids() and not is_valid_qdrant_point_id(sid):
            return True
        return False

    def _evict_ids_from_layer1(self, dead_ids: List[str]) -> None:
        dead_set = {str(did) for did in (dead_ids or []) if str(did)}
        if not dead_set or not self.spreading_comp:
            return
        pool = getattr(self.spreading_comp, "layer_1_pool", None)
        if isinstance(pool, dict):
            for did in dead_set:
                pool.pop(did, None)
        if getattr(self.spreading_comp, "persist", False):
            self.spreading_comp._save_pool_to_db()
            try:
                conn = self.spreading_comp._connect_db()
                try:
                    with conn:
                        placeholders = ",".join("?" for _ in dead_set)
                        if placeholders:
                            conn.execute(
                                f"DELETE FROM layer_1_pool WHERE id IN ({placeholders})",
                                tuple(dead_set),
                            )
                finally:
                    conn.close()
            except Exception:
                pass

    def _select_candidate(self, now_ts: int) -> Optional[Any]:
        stale_cutoff = now_ts - 86400
        if self.spreading_comp and getattr(self.spreading_comp, "layer_1_pool", None):
            invalid_ids = [
                str(item.id)
                for item in list(self.spreading_comp.layer_1_pool.values())
                if self._is_non_vector_pool_item(item)
            ]
            if invalid_ids:
                self._evict_ids_from_layer1(invalid_ids)

            pool_items = list(self.spreading_comp.layer_1_pool.values())
            ungroomed = [
                item for item in pool_items if int(getattr(item, "groomed_at", 0) or 0) == 0
            ]
            if ungroomed:
                ungroomed.sort(
                    key=lambda item: (item.priority, item.last_similarity),
                    reverse=True,
                )
                return ungroomed[0]

            stale = [
                item
                for item in pool_items
                if int(getattr(item, "groomed_at", 0) or 0) < stale_cutoff
            ]
            if stale:
                stale.sort(key=lambda item: int(getattr(item, "groomed_at", 0) or 0))
                return stale[0]

        return self._select_candidate_from_qdrant_scroll(now_ts)

    def _select_candidate_from_qdrant_scroll(self, now_ts: int) -> Optional[Any]:
        if not self.vector_comp:
            return None
        client = getattr(self.vector_comp, "_client", None)
        if client is None or not hasattr(client, "scroll"):
            return None

        collection_name = getattr(self.vector_comp, "collection_name", None) or getattr(
            self.vector_comp, "collection", "agent_memory"
        )
        stale_cutoff = now_ts - 86400
        from src.components.spreading_activation import Layer1Item

        # Check up to 2 scroll pages if buffered points were already freshly groomed
        for _ in range(2):
            while self._scroll_buffer:
                pt = self._scroll_buffer.pop(0)
                pt_id = str(getattr(pt, "id", "") or "")
                if not pt_id or pt_id in self._recently_deleted_ids:
                    continue
                payload = dict(getattr(pt, "payload", None) or {})
                groomed_at = int(payload.get("groomed_at", 0) or 0)
                if groomed_at == 0 or groomed_at < stale_cutoff:
                    content = str(payload.get("text") or payload.get("content") or "").strip()
                    if not content:
                        continue
                    return Layer1Item(
                        id=pt_id,
                        content=content,
                        metadata=payload,
                        hits=1,
                        age=0,
                        last_similarity=0.0,
                        groomed_at=groomed_at,
                    )

            try:
                scroll_res = client.scroll(
                    collection_name=collection_name,
                    offset=self._qdrant_scroll_offset,
                    limit=10,
                    with_payload=True,
                    with_vectors=False,
                )
                if isinstance(scroll_res, tuple) and len(scroll_res) == 2:
                    points, next_offset = scroll_res
                else:
                    points, next_offset = (scroll_res or []), None
                self._qdrant_scroll_offset = next_offset
                self._scroll_buffer = list(points or [])
            except Exception:
                self._qdrant_scroll_offset = None
                self._scroll_buffer = []
                return None

            if not self._scroll_buffer:
                return None

        return None

    def _stamp_qdrant_groomed_at(self, point_id: str, now_ts: int) -> None:
        if not self.vector_comp:
            return
        if self._requires_qdrant_point_ids() and not is_valid_qdrant_point_id(point_id):
            return
        client = getattr(self.vector_comp, "_client", None)
        if client is None or not hasattr(client, "set_payload"):
            return
        collection_name = getattr(self.vector_comp, "collection_name", None) or getattr(
            self.vector_comp, "collection", "agent_memory"
        )
        try:
            client.set_payload(
                collection_name=collection_name,
                payload={"groomed_at": int(now_ts)},
                points=[str(point_id)],
            )
        except Exception:
            pass

    def _collapse_in_layer1(
        self,
        target: Any,
        absorbed_ids: List[str],
        merged_content: str,
        now_ts: int,
        fast_path: bool = False,
    ) -> None:
        if not self.spreading_comp:
            target.content = merged_content
            target.groomed_at = now_ts
            return
        pool = self.spreading_comp.layer_1_pool
        absorbed_set = {str(aid) for aid in absorbed_ids if str(aid) != str(target.id)}

        if fast_path:
            all_hits = [target.hits] + [
                pool[aid].hits for aid in absorbed_set if aid in pool
            ]
            target.hits = max(all_hits) + len(absorbed_set)
        else:
            extra_hits = sum(
                pool[aid].hits if aid in pool else 1 for aid in absorbed_set
            )
            target.hits = target.hits + extra_hits

        all_ages = [target.age] + [
            pool[aid].age for aid in absorbed_set if aid in pool
        ]
        target.age = min(all_ages)
        target.content = merged_content
        target.groomed_at = now_ts

        for aid in absorbed_set:
            pool.pop(aid, None)

        if getattr(self.spreading_comp, "persist", False):
            self.spreading_comp._save_pool_to_db()
            # Also remove absorbed IDs from any other thread rows in SQLite layer_1_pool
            try:
                conn = self.spreading_comp._connect_db()
                try:
                    with conn:
                        placeholders = ",".join("?" for _ in absorbed_set)
                        if placeholders:
                            conn.execute(
                                f"DELETE FROM layer_1_pool WHERE id IN ({placeholders})",
                                tuple(absorbed_set),
                            )
                finally:
                    conn.close()
            except Exception:
                pass

    @staticmethod
    def _parse_merge_json(raw_text: str) -> Dict[str, Any]:
        clean = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.DOTALL).strip()
        if "<think>" in clean:
            clean = clean.split("<think>", 1)[0].strip()
        if clean.startswith("```"):
            clean = re.sub(r"^```(?:json)?\s*", "", clean)
            clean = re.sub(r"\s*```$", "", clean)
        try:
            return json.loads(clean)
        except Exception:
            m = re.search(r"\{.*\}", clean, flags=re.DOTALL)
            if m:
                try:
                    return json.loads(m.group(0))
                except Exception:
                    pass
        return {"should_merge": False}

    async def _ask_llm_to_merge(
        self, target: Any, neighbors: List[Dict[str, Any]], span: MetricSpan
    ) -> Dict[str, Any]:
        entries_text = f"[Memory Primary (ID: {target.id})]:\n{target.content}\n\n"
        for idx, n in enumerate(neighbors, start=1):
            entries_text += (
                f"[Neighbor {idx} (ID: {n['id']}, similarity={n.get('score', 0.0):.3f})]:\n"
                f"{n.get('content', '')}\n\n"
            )

        prompt = (
            "You are a memory consolidation daemon for an autonomous AI agent.\n"
            "Inspect the following closely related semantic memories (cosine similarity >= 0.88).\n"
            "If they express overlapping or redundant facts/insights that can be losslessly consolidated "
            "into a single self-contained memory block (preserving all specific names, dates, numbers, "
            "book/chunk references, and conclusions), return JSON:\n"
            '{"should_merge": true, "merged_content": "..."}\n'
            "If they represent genuinely distinct facts that should remain separate, return JSON:\n"
            '{"should_merge": false}\n'
            "Return ONLY valid JSON.\n\n"
            f"{entries_text}"
        )

        span.inc("request_tokens", count_tokens(prompt))
        span.inc("request_bytes", len(prompt.encode("utf-8")))

        with span.subtimer("llm_call_ms"):
            stream = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=self.max_output_tokens,
                stream=True,
                stream_options={"include_usage": True},
            )
            resp_text = ""
            usage = None
            async for chunk in stream:
                parsed_usage = extract_chunk_usage(chunk, prev_usage=usage)
                if parsed_usage is not None:
                    usage = parsed_usage
                if (
                    chunk.choices
                    and chunk.choices[0].delta
                    and chunk.choices[0].delta.content
                ):
                    resp_text += chunk.choices[0].delta.content

        resp_text = re.sub(r"<think>.*?</think>", "", resp_text or "", flags=re.DOTALL).strip()
        if "<think>" in resp_text:
            resp_text = resp_text.split("<think>", 1)[0].strip()

        if usage:
            if usage.get("prompt_tokens"):
                span.set_counter("request_tokens", int(usage["prompt_tokens"]))
            if usage.get("cached_tokens") is not None:
                span.set_counter("cached_tokens", int(usage["cached_tokens"]))
            if usage.get("thinking_tokens") is not None:
                span.set_counter("thinking_tokens", int(usage["thinking_tokens"]))
        span.inc("response_tokens", (usage or {}).get("completion_tokens") or count_tokens(resp_text))
        span.inc("response_bytes", len(resp_text.encode("utf-8")))
        return self._parse_merge_json(resp_text)

    async def run_gardening_pass(self) -> Dict[str, Any]:
        """Executes a single Layer-1-driven semantic deduplication pass (Daemon 1: Clutter Merger)."""
        self._discover_components()
        if not self.vector_comp:
            return {"status": "skipped_missing_components"}

        now_ts = int(time.time())
        target = self._select_candidate(now_ts)
        if target is None:
            return {"status": "no_ungroomed_candidates"}

        with MetricSpan(
            operation="memory_garden",
            agent=self.agent_name,
            thread=self.thread_id,
            component="memory_gardener",
            type="clutter_merger",
            model=self.model_name,
            exec_location=infer_exec_location(self.api_url),
        ) as span:
            with span.subtimer("db_lookup_ms"):
                if hasattr(self.vector_comp, "inspect_neighbors_by_id"):
                    exists_in_qdrant, neighbors = self.vector_comp.inspect_neighbors_by_id(
                        target.id, top_k=5, score_threshold=0.88
                    )
                else:
                    exists_in_qdrant = True
                    neighbors = self.vector_comp.find_neighbors_by_id(
                        target.id, top_k=5, score_threshold=0.88
                    )
            span.inc("db_lookup", 1)
            span.inc("db_lookup_records", len(neighbors))

            if not exists_in_qdrant:
                self._evict_ids_from_layer1([str(target.id)])
                return {"status": "evicted_missing", "target_id": target.id}

            if not neighbors:
                target.groomed_at = now_ts
                self._stamp_qdrant_groomed_at(target.id, now_ts)
                if self.spreading_comp and getattr(self.spreading_comp, "persist", False):
                    self.spreading_comp._save_pool_to_db()
                return {"status": "clean", "target_id": target.id}

            fast_neighbors = [
                n for n in neighbors if float(n.get("score", 0.0)) >= 0.985
            ]
            if fast_neighbors:
                candidates = [(len(target.content or ""), target.content)] + [
                    (len(n.get("content") or ""), n.get("content") or "")
                    for n in fast_neighbors
                ]
                candidates.sort(key=lambda x: x[0], reverse=True)
                best_content = candidates[0][1]
                redundant_ids = [str(n["id"]) for n in fast_neighbors]

                with span.subtimer("db_save_ms"):
                    updated_meta = dict(target.metadata or {})
                    updated_meta["groomed_at"] = now_ts
                    if best_content != target.content:
                        self.vector_comp.upsert_point(
                            target.id, best_content, updated_meta
                        )
                    else:
                        self._stamp_qdrant_groomed_at(target.id, now_ts)
                    self.vector_comp.delete_points(redundant_ids)
                    self._recently_deleted_ids.update(redundant_ids)
                    self._collapse_in_layer1(
                        target,
                        redundant_ids,
                        best_content,
                        now_ts,
                        fast_path=True,
                    )
                span.inc("db_save", 1)
                span.inc("merged_records", len(redundant_ids))
                return {
                    "status": "fast_merged",
                    "target_id": target.id,
                    "deleted_ids": redundant_ids,
                }

            # LLM Synthesis Path (0.88 <= sim < 0.985)
            decision = await self._ask_llm_to_merge(target, neighbors, span)
            merged_content = str(decision.get("merged_content") or "").strip()
            cluster_lengths = [len(target.content or "")] + [
                len(n.get("content") or "") for n in neighbors if n.get("content")
            ]
            min_cluster_len = min(cluster_lengths) if cluster_lengths else 0
            min_required_len = int(0.5 * min_cluster_len)

            if (
                decision.get("should_merge")
                and merged_content
                and len(merged_content) >= min_required_len
            ):
                neighbor_ids = [str(n["id"]) for n in neighbors]
                with span.subtimer("db_save_ms"):
                    updated_meta = dict(target.metadata or {})
                    updated_meta["groomed_at"] = now_ts
                    self.vector_comp.upsert_point(
                        target.id, merged_content, updated_meta
                    )
                    self.vector_comp.delete_points(neighbor_ids)
                    self._recently_deleted_ids.update(neighbor_ids)
                    self._collapse_in_layer1(
                        target,
                        neighbor_ids,
                        merged_content,
                        now_ts,
                        fast_path=False,
                    )
                span.inc("db_save", 1)
                span.inc("merged_records", len(neighbor_ids))
                return {
                    "status": "llm_merged",
                    "target_id": target.id,
                    "deleted_ids": neighbor_ids,
                }

            target.groomed_at = now_ts
            self._stamp_qdrant_groomed_at(target.id, now_ts)
            if self.spreading_comp and getattr(self.spreading_comp, "persist", False):
                self.spreading_comp._save_pool_to_db()
            return {"status": "kept_separate", "target_id": target.id}

    async def run_gardening_batch(self, count: Optional[int] = None) -> List[Dict[str, Any]]:
        """Executes up to `candidates_per_pass` (default 2) candidate checks per scheduled pass."""
        if len(self._recently_deleted_ids) > 500:
            self._recently_deleted_ids.clear()
        n = max(1, int(count if count is not None else self.candidates_per_pass))
        results: List[Dict[str, Any]] = []
        for _ in range(n):
            res = await self.run_gardening_pass()
            results.append(res)
            if res.get("status") in ("no_ungroomed_candidates", "skipped_missing_components"):
                break
        return results
