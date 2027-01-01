import sys
import time
import uuid
import requests
from datetime import datetime, timezone
from typing import List, Callable, Dict, Any
from qdrant_client.models import VectorParams, Distance, PointStruct, PointIdsList
from src.components.base import BaseComponent, read_only_tool
from src.utils.archive import get_active_archival_log_id
from src.utils.config import load_config
from src.utils.metrics import MetricSpan
from src.utils.qdrant import create_qdrant_client


def is_valid_qdrant_point_id(point_id: Any) -> bool:
    """
    Returns True if `point_id` conforms to Qdrant's point ID contract:
    either a valid UUID string or an unsigned 64-bit integer.
    """
    if isinstance(point_id, bool) or point_id is None:
        return False
    if isinstance(point_id, int):
        return 0 <= point_id <= (2**64 - 1)
    s = str(point_id).strip()
    if not s:
        return False
    if s.isdigit():
        return 0 <= int(s) <= (2**64 - 1)
    try:
        uuid.UUID(s)
        return True
    except (ValueError, AttributeError, TypeError):
        return False

class VectorMemoryComponent(BaseComponent):
    """
    Provides the agent with a personal, writable vector database.
    Allows the agent to save unstructured thoughts, lore, and facts, 
    and retrieve them later using semantic search.
    """
    def __init__(self, collection_name: str = None, thread_id: str = "main"):
        self.config = load_config()
        self.agent_name = self.config.get("agent", {}).get("name", "Thunk")
        self.thread_id = (thread_id or "main").strip() or "main"
        self.host = self.config["vectordb"]["host"]
        self.port = self.config["vectordb"]["port"]
        
        if collection_name is None:
            vectordb_cfg = self.config.get("vectordb", {})
            if "memory_collection" not in vectordb_cfg or not vectordb_cfg["memory_collection"]:
                raise ValueError("VectorMemoryComponent requires 'memory_collection' to be explicitly defined in config under [vectordb].memory_collection")
            self.collection = vectordb_cfg["memory_collection"]
        else:
            self.collection = collection_name
        
        self.ollama_url = self.config["embeddings"]["api_url"]
        self.embed_model = self.config["embeddings"]["model_name"]
        self.api_key = self.config["embeddings"]["api_key"]

        self.chunk_size = int(self.config.get("vectordb", {}).get("chunk_size", 4000))
        self.chunk_overlap = int(self.config.get("vectordb", {}).get("chunk_overlap", 400))
        self.max_retries = 5
        self.retry_base_delay = 2.0
        
        self._client = None
        self._ensure_collection()

    def _create_client(self):
        return create_qdrant_client(self.config, host=self.host, port=self.port)

    def _ensure_collection(self):
        """Creates the collection in Qdrant if it doesn't exist. Retries loudly and exits on failure."""
        for attempt in range(self.max_retries):
            try:
                client = self._create_client()
                try:
                    client.get_collection(self.collection)
                except Exception:
                    print(f"[VectorMemory] Creating collection '{self.collection}'...")
                    client.create_collection(
                        collection_name=self.collection,
                        vectors_config=VectorParams(size=768, distance=Distance.COSINE),
                    )
                self._client = client
                return
            except Exception as e:
                print(
                    f"[VectorMemory ERROR] Collection initialization attempt {attempt + 1}/{self.max_retries} failed: {e}",
                    flush=True,
                )
                if attempt + 1 < self.max_retries:
                    delay = self.retry_base_delay * (2 ** attempt)
                    if delay > 0:
                        time.sleep(delay)

        print(
            f"[VectorMemory FATAL] Failed to initialize Qdrant collection '{self.collection}' after {self.max_retries} attempts. Exiting process.",
            flush=True,
        )
        sys.exit(1)

    def _chunk_text(self, text: str) -> List[str]:
        """Splits text exceeding chunk_size into overlapping chunks that fit the embedding context window."""
        if len(text) <= self.chunk_size:
            return [text]

        raw_chunks = []
        start = 0
        step = max(1, self.chunk_size - self.chunk_overlap)
        while start < len(text):
            end = start + self.chunk_size
            raw_chunks.append(text[start:end])
            if end >= len(text):
                break
            start += step

        if text.startswith("Consolidated Memory Block:") and len(raw_chunks) > 1:
            total = len(raw_chunks)
            formatted = [raw_chunks[0]]
            for idx in range(1, total):
                formatted.append(f"Consolidated Memory Block (Part {idx + 1}/{total}):\n{raw_chunks[idx]}")
            return formatted

        return raw_chunks

    def get_system_prompt_addition(self) -> str:
        return (
            "You have a personal Semantic Vector Memory. Use `save_semantic_memory` "
            "to store unstructured facts, thoughts, or lore. "
            "(To retrieve them, use the `global_search` tool). "
            "Use `dump_semantic_memory` to view all saved items."
        )

    def get_tools(self) -> List[Callable]:
        # Expose the save tool and the dump tool directly
        return [self.save_semantic_memory, self.dump_semantic_memory]

    def execute_search(self, query: str) -> str:
        """Standardized interface for GlobalSearchComponent."""
        return self.search_semantic_memory(query, num_results=2)

    def _get_embedding(self, text: str) -> list[float]:
        """Helper to call the embeddings API."""
        agent_name = getattr(getattr(self, "agent", None), "name", None) or getattr(self, "agent_name", "Thunk")
        thread_id = getattr(getattr(self, "agent", None), "thread_id", None) or getattr(self, "thread_id", "main") or "main"
        headers = {
            "X-Agent-ID": f"{agent_name}-{thread_id}-vector_memory",
            "X-Cache-Scope": "stateless",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
            
        response = requests.post(
            self.ollama_url, 
            json={
                "model": self.embed_model,
                "prompt": text
            },
            headers=headers
        )
        response.raise_for_status()
        data = response.json()
        embedding = data.get("embedding")
        if not embedding:
            raise ValueError(f"Embeddings API returned empty embedding: {data}")
        return embedding

    def _embed_with_auto_split(self, text: str) -> List[tuple[str, list[float]]]:
        """
        Embeds a text chunk. If the embedding endpoint rejects the chunk for exceeding
        the model's token context window (e.g. dense punctuation or code), recursively
        splits the chunk in half so no content is lost or rejected.
        """
        try:
            return [(text, self._get_embedding(text))]
        except requests.exceptions.HTTPError as e:
            resp_text = e.response.text if e.response is not None else ""
            if "exceeds the context length" in resp_text and len(text) > 200:
                mid = len(text) // 2
                print(
                    f"[VectorMemory] Chunk of {len(text)} chars exceeded embedding token context; splitting in half...",
                    flush=True,
                )
                return self._embed_with_auto_split(text[:mid]) + self._embed_with_auto_split(text[mid:])
            raise

    def save_semantic_memory(self, content: str, **kwargs) -> str:
        """
        Saves a block of text into your personal semantic memory. 
        You can search for this later using meaning/concepts.
        """
        print(f"[VectorMemory] Saving memory: {content[:50]}...")
        chunks = self._chunk_text(content)
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        extra_metadata = dict(kwargs.get("metadata") or {})
        extra_metadata.setdefault("memory_type", "deliberate")
        agent_obj = getattr(self, "agent", None)
        agent_thread_id = getattr(agent_obj, "thread_id", None)
        agent_name = getattr(agent_obj, "name", None) or getattr(self, "agent_name", "Thunk")
        thread_id = agent_thread_id or getattr(self, "thread_id", "main") or "main"
        if agent_thread_id and "thread_id" not in extra_metadata:
            extra_metadata["thread_id"] = agent_thread_id
        if "archival_log_id" not in extra_metadata:
            active_log_id = get_active_archival_log_id(agent_obj)
            if active_log_id is not None:
                extra_metadata["archival_log_id"] = int(active_log_id)

        with MetricSpan(
            operation="vector_save",
            agent=agent_name,
            thread=thread_id,
            component="vector_memory",
            model=self.embed_model,
        ) as span:
            span.inc("request_bytes", len((content or "").encode("utf-8")))
            for attempt in range(self.max_retries):
                try:
                    if not self._client:
                        self._client = self._create_client()

                    points = []
                    with span.subtimer("embedding_ms"):
                        for chunk in chunks:
                            for sub_chunk, vector in self._embed_with_auto_split(chunk):
                                payload = {
                                    "text": sub_chunk,
                                    "timestamp": timestamp,
                                    **extra_metadata,
                                }
                                point_id = str(uuid.uuid4())
                                if hasattr(self._client, "search"):
                                    try:
                                        existing = self._client.search(
                                            collection_name=self.collection,
                                            query_vector=vector,
                                            limit=1,
                                            score_threshold=0.985,
                                        )
                                        if existing and float(existing[0].score) >= 0.985:
                                            point_id = str(existing[0].id)
                                    except Exception:
                                        pass
                                points.append(PointStruct(id=point_id, vector=vector, payload=payload))

                    with span.subtimer("db_save_ms"):
                        self._client.upsert(
                            collection_name=self.collection,
                            points=points,
                        )
                    span.inc("db_save", 1)
                    span.inc("db_save_records", len(points))
                    return "Memory saved successfully."

                except Exception as e:
                    print(
                        f"[VectorMemory ERROR] Save memory attempt {attempt + 1}/{self.max_retries} failed: {e}",
                        flush=True,
                    )
                    if attempt + 1 < self.max_retries:
                        span.inc("retries", 1)
                        delay = self.retry_base_delay * (2 ** attempt)
                        if delay > 0:
                            time.sleep(delay)

            span.fail()
            span.finish()
            print(
                f"[VectorMemory FATAL] Failed to save semantic memory after {self.max_retries} attempts. Exiting process.",
                flush=True,
            )
            sys.exit(1)

    def search_semantic_memory_raw(self, query: str, num_results: int = 8) -> List[Dict[str, Any]]:
        """
        Searches personal semantic memory and returns raw structured hits:
        [{"id": str, "content": str, "metadata": dict, "score": float}, ...]
        """
        print(f"[VectorMemory] Searching raw hits (limit={num_results}) for: '{query[:80]}'")
        agent_name = getattr(getattr(self, "agent", None), "name", None) or getattr(self, "agent_name", "Thunk")
        thread_id = getattr(getattr(self, "agent", None), "thread_id", None) or getattr(self, "thread_id", "main") or "main"

        with MetricSpan(
            operation="vector_search",
            agent=agent_name,
            thread=thread_id,
            component="vector_memory",
            model=self.embed_model,
        ) as span:
            span.inc("request_bytes", len((query or "").encode("utf-8")))
            if not self._client:
                self._client = self._create_client()

            with span.subtimer("embedding_ms"):
                query_vector = self._get_embedding(query)

            with span.subtimer("db_lookup_ms"):
                search_result = self._client.search(
                    collection_name=self.collection,
                    query_vector=query_vector,
                    limit=num_results,
                )

            span.inc("db_lookup", 1)
            span.inc("db_lookup_records", len(search_result))

            hits = []
            for hit in search_result:
                payload = dict(hit.payload or {})
                hits.append(
                    {
                        "id": str(hit.id),
                        "content": payload.get("text") or payload.get("content") or "",
                        "timestamp": payload.get("timestamp", ""),
                        "metadata": payload,
                        "score": float(hit.score),
                    }
                )
            return hits

    def search_semantic_memory(self, query: str, num_results: int = 3) -> str:
        """
        Searches your personal semantic memory for saved facts related to the query.
        Returns the closest matches.
        """
        print(f"[VectorMemory] Searching for: '{query}'")
        agent_name = getattr(getattr(self, "agent", None), "name", None) or getattr(self, "agent_name", "Thunk")
        thread_id = getattr(getattr(self, "agent", None), "thread_id", None) or getattr(self, "thread_id", "main") or "main"

        with MetricSpan(
            operation="vector_search",
            agent=agent_name,
            thread=thread_id,
            component="vector_memory",
            model=self.embed_model,
        ) as span:
            span.inc("request_bytes", len((query or "").encode("utf-8")))
            try:
                if not self._client:
                    self._client = self._create_client()
                    
                with span.subtimer("embedding_ms"):
                    query_vector = self._get_embedding(query)
                
                with span.subtimer("db_lookup_ms"):
                    search_result = self._client.search(
                        collection_name=self.collection,
                        query_vector=query_vector,
                        limit=num_results
                    )
                span.inc("db_lookup", 1)
                span.inc("db_lookup_records", len(search_result))
                
                if not search_result:
                    return f"No relevant memories found for '{query}'."
                    
                results = []
                for i, hit in enumerate(search_result):
                    payload = hit.payload or {}
                    text = payload.get('text', '')
                    timestamp = payload.get('timestamp', 'Unknown Time')
                    log_id = payload.get('archival_log_id')
                    log_part = f", log #{log_id}" if log_id is not None else ""
                    score = round(hit.score, 3)
                    results.append(f"--- Memory {i+1} (Relevance: {score}, Saved: {timestamp}{log_part}) ---\n{text}")
                    
                return "\n\n".join(results)
                
            except Exception as e:
                span.fail()
                return f"Error accessing semantic memory: {str(e)}"

    @read_only_tool
    def dump_semantic_memory(self, limit: int = 10, offset: int = 0) -> str:
        """
        Dumps the raw contents of your personal semantic memory. 
        Use this tool to see exactly what you have stored in the vector database.
        Use limit and offset to paginate through large memory collections.
        """
        print(f"[VectorMemory] Dumping memory (limit={limit}, offset={offset})...")
        try:
            if not self._client:
                self._client = self._create_client()
            
            # Use scroll to retrieve raw points without vector search
            result, next_page_offset = self._client.scroll(
                collection_name=self.collection,
                limit=limit,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            
            if not result:
                return f"No memories found (offset={offset})."
                
            dump_lines = []
            for i, point in enumerate(result):
                payload = point.payload or {}
                text = payload.get('text', '')
                timestamp = payload.get('timestamp', 'Unknown Time')
                log_id = payload.get('archival_log_id')
                log_part = f", log #{log_id}" if log_id is not None else ""
                dump_lines.append(f"--- Record {offset + i + 1} (Saved: {timestamp}{log_part}) ID: {point.id} ---\n{text}")
                
            response = "\n\n".join(dump_lines)
            if next_page_offset:
                response += f"\n\n(More records exist. To view them, call this tool again with offset={next_page_offset})"
            else:
                response += f"\n\n(End of memory records)"
                
            return response
            
        except Exception as e:
            return f"Error dumping semantic memory: {str(e)}"

    def inspect_neighbors_by_id(
        self, point_id: str, top_k: int = 5, score_threshold: float = 0.88
    ) -> tuple[bool, List[Dict[str, Any]]]:
        """
        Retrieves `point_id` from Qdrant and returns `(exists_in_qdrant, neighbors)`.
        If `point_id` is not a valid Qdrant point ID (UUID or uint64) or no longer exists in Qdrant,
        returns `(False, [])` without raising a 400 Bad Request.
        """
        if not is_valid_qdrant_point_id(point_id):
            return False, []

        if not self._client:
            self._client = self._create_client()

        records = self._client.retrieve(
            collection_name=self.collection,
            ids=[point_id],
            with_payload=True,
            with_vectors=True,
        )
        if not records or getattr(records[0], "vector", None) is None:
            return False, []

        vec = records[0].vector
        hits = self._client.search(
            collection_name=self.collection,
            query_vector=vec,
            limit=top_k + 1,
            score_threshold=score_threshold,
        )

        neighbors: List[Dict[str, Any]] = []
        for hit in hits:
            if str(hit.id) == str(point_id):
                continue
            payload = dict(hit.payload or {})
            neighbors.append(
                {
                    "id": str(hit.id),
                    "content": payload.get("text", ""),
                    "metadata": payload,
                    "score": float(hit.score),
                }
            )
            if len(neighbors) >= top_k:
                break
        return True, neighbors

    def find_neighbors_by_id(
        self, point_id: str, top_k: int = 5, score_threshold: float = 0.88
    ) -> List[Dict[str, Any]]:
        """
        Retrieves the embedding vector for `point_id` from Qdrant and returns up to `top_k`
        nearest neighbors with cosine similarity >= `score_threshold` (excluding `point_id` itself).
        """
        _, neighbors = self.inspect_neighbors_by_id(
            point_id, top_k=top_k, score_threshold=score_threshold
        )
        return neighbors

    def delete_points(self, point_ids: List[str]) -> None:
        """Deletes the specified point IDs from Qdrant."""
        if not point_ids:
            return
        if not self._client:
            self._client = self._create_client()
        self._client.delete(
            collection_name=self.collection,
            points_selector=PointIdsList(points=[str(pid) for pid in point_ids]),
        )

    def upsert_point(self, point_id: str, content: str, metadata: Dict[str, Any] = None) -> None:
        """Embeds `content` and upserts `point_id` in place in Qdrant."""
        if not self._client:
            self._client = self._create_client()
        vector = self._get_embedding(content)
        timestamp = datetime.utcnow().isoformat() + "Z"
        payload = {
            "text": content,
            "timestamp": timestamp,
            "memory_type": "deliberate",
            **dict(metadata or {}),
        }
        self._client.upsert(
            collection_name=self.collection,
            points=[PointStruct(id=str(point_id), vector=vector, payload=payload)],
        )
