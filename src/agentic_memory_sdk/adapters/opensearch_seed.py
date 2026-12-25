from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Sequence

from ..auth import AwsIamDatabaseAuthProvider
from ..governance import EntityResolutionGuard
from ..models import (
    EpisodicRecord,
    GraphVertexUpsert,
    HarmonicCueAnchorRecord,
    MemoryRevisionRecord,
    OutboxOperation,
    PlatformTenantContext,
)
from ..ports import EpisodicAndSeedStoreAdapter


class OpenSearchSeedAdapter(EpisodicAndSeedStoreAdapter):
    """
    Swappable Amazon OpenSearch adapter for Tier 1 Episodic Search and Tier 2 Hybrid
    (BM25 + k-NN HNSW) Entry-Point Seeding & Entity Resolution Blocking.
    Enforces tenant_id and namespace isolation filters on every query and write.
    Can be paired with PostgreSQL (RegistryStoreAdapter) and Amazon Neptune (GraphStoreAdapter).
    """

    def __init__(
        self,
        hosts: list[dict[str, Any]] | list[str],
        http_auth: tuple[str, str] | Any = None,
        seed_index_name: str = "platform_graph_seeds",
        episodic_index_name: str = "platform_episodic_memories",
        cue_index_name: str = "platform_harmonic_cues",
        outbox_index_name: str = "platform_graph_outbox",
        use_ssl: bool = True,
        aws_auth_provider: AwsIamDatabaseAuthProvider | None = None,
        aws_region: str = "us-east-1",
        aws_service: str = "es",
    ):
        if not hosts:
            raise ValueError("OpenSearchSeedAdapter requires at least one host in `hosts`.")
        self.hosts = hosts
        self.http_auth = http_auth
        self.seed_index = seed_index_name
        self.episodic_index = episodic_index_name
        self.cue_index = cue_index_name
        self.outbox_index = outbox_index_name
        self.use_ssl = use_ssl
        self.aws_auth_provider = aws_auth_provider
        self.aws_region = aws_region
        self.aws_service = aws_service
        self._client: Any = None

    def _get_client(self):
        if self._client is None:
            from opensearchpy import AsyncOpenSearch

            resolved_auth = self.http_auth
            if resolved_auth is None and self.aws_auth_provider is not None:
                from opensearchpy import AWSV4SignerAsyncAuth

                session = self.aws_auth_provider.get_boto3_session()
                creds = session.get_credentials()
                if creds is None:
                    raise RuntimeError(
                        "AwsIamDatabaseAuthProvider returned no AWS credentials for OpenSearch SigV4 signing."
                    )
                resolved_auth = AWSV4SignerAsyncAuth(
                    creds, self.aws_region, self.aws_service
                )

            self._client = AsyncOpenSearch(
                hosts=self.hosts,
                http_auth=resolved_auth,
                use_ssl=self.use_ssl,
                verify_certs=self.use_ssl,
            )
        return self._client

    async def ensure_indices(self, embedding_dim: int = 1536) -> None:
        """Idempotently creates OpenSearch k-NN + keyword indices for episodes, seeds, cues, and outbox."""
        client = self._get_client()
        knn_vec_field = {
            "type": "knn_vector",
            "dimension": embedding_dim,
            "method": {
                "name": "hnsw",
                "space_type": "cosinesimil",
                "engine": "lucene",
            },
        }
        index_specs: dict[str, dict[str, Any]] = {
            self.episodic_index: {
                "settings": {"index": {"knn": True}},
                "mappings": {
                    "properties": {
                        "episode_id": {"type": "keyword"},
                        "tenant_id": {"type": "keyword"},
                        "app_name": {"type": "keyword"},
                        "user_id": {"type": "keyword"},
                        "session_id": {"type": "keyword"},
                        "namespace": {"type": "keyword"},
                        "author": {"type": "keyword"},
                        "content_text": {"type": "text"},
                        "primary_abstraction": {"type": "text"},
                        "cue_anchors": {"type": "text"},
                        "embedding": knn_vec_field,
                        "created_at": {"type": "date"},
                        "expires_at": {"type": "keyword"},
                        "metadata": {"type": "object", "enabled": False},
                    }
                },
            },
            self.seed_index: {
                "settings": {"index": {"knn": True}},
                "mappings": {
                    "properties": {
                        "vertex_id": {"type": "keyword"},
                        "tenant_id": {"type": "keyword"},
                        "namespace": {"type": "keyword"},
                        "entity_class": {"type": "keyword"},
                        "upper_class": {"type": "keyword"},
                        "canonical_name": {
                            "type": "text",
                            "fields": {"keyword": {"type": "keyword"}},
                        },
                        "summary": {"type": "text"},
                        "embedding": knn_vec_field,
                    }
                },
            },
            self.cue_index: {
                "settings": {"index": {"knn": True}},
                "mappings": {
                    "properties": {
                        "cue_id": {"type": "keyword"},
                        "tenant_id": {"type": "keyword"},
                        "app_name": {"type": "keyword"},
                        "user_id": {"type": "keyword"},
                        "namespace": {"type": "keyword"},
                        "cue_text": {"type": "text"},
                        "linked_episode_ids": {"type": "keyword"},
                        "embedding": knn_vec_field,
                    }
                },
            },
            self.outbox_index: {
                "mappings": {
                    "properties": {
                        "outbox_id": {"type": "keyword"},
                        "tenant_id": {"type": "keyword"},
                        "operation_type": {"type": "keyword"},
                        "payload": {"type": "object", "enabled": False},
                        "status": {"type": "keyword"},
                        "attempts": {"type": "integer"},
                        "last_error": {"type": "text"},
                        "created_at": {"type": "date"},
                        "processed_at": {"type": "date"},
                    }
                }
            },
        }
        for idx_name, body in index_specs.items():
            exists = await client.indices.exists(index=idx_name)
            if not exists:
                await client.indices.create(index=idx_name, body=body)

    @staticmethod
    def _assert_bulk_succeeded(resp: dict[str, Any] | None, context: str) -> None:
        if isinstance(resp, dict) and resp.get("errors"):
            raise RuntimeError(f"OpenSearch bulk write reported item errors during {context}: {resp}")

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None

    async def resolve_existing_vertex_id(
        self,
        ctx: PlatformTenantContext,
        entity_class: str,
        canonical_name: str,
        embedding: list[float],
        similarity_threshold: float = 0.91,
    ) -> str | None:
        client = self._get_client()
        security_filter = [
            {"term": {"tenant_id": ctx.tenant_id}},
            {"terms": {"namespace": ctx.read_namespaces}},
            {"term": {"entity_class": entity_class}},
        ]
        query_body = {
            "size": 1,
            "query": {
                "bool": {
                    "filter": security_filter,
                    "should": [
                        {"term": {"canonical_name.keyword": canonical_name}},
                        {
                            "knn": {
                                "embedding": {
                                    "vector": embedding,
                                    "k": 3,
                                    "filter": {"bool": {"filter": security_filter}},
                                }
                            }
                        },
                    ],
                    "minimum_should_match": 1,
                }
            },
        }
        resp = await client.search(index=self.seed_index, body=query_body)
        hits = resp.get("hits", {}).get("hits", [])
        for hit in hits:
            src = hit["_source"]
            cand_name = src.get("canonical_name", "")
            score = float(hit.get("_score", 0.0))
            if EntityResolutionGuard.can_merge(
                cand_name, canonical_name, score, similarity_threshold
            ):
                return src["vertex_id"]
        return None

    async def commit_episodes_and_outbox(
        self,
        ctx: PlatformTenantContext,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
    ) -> None:
        client = self._get_client()
        allowed_write_ns = {ctx.write_namespace, ctx.app_private_namespace}

        bulk_ops: list[dict[str, Any]] = []
        for ep in episodes:
            if ep.tenant_id != ctx.tenant_id or ep.app_name != ctx.app_name:
                raise PermissionError("OpenSearch episodic write tenant/app isolation error")
            bulk_ops.append({"index": {"_index": self.episodic_index, "_id": ep.episode_id}})
            bulk_ops.append(
                {
                    "episode_id": ep.episode_id,
                    "tenant_id": ep.tenant_id,
                    "app_name": ep.app_name,
                    "user_id": ep.user_id,
                    "session_id": ep.session_id,
                    "namespace": ep.namespace,
                    "author": ep.author,
                    "content_text": ep.content_text,
                    "primary_abstraction": ep.primary_abstraction,
                    "cue_anchors": ep.cue_anchors,
                    "embedding": ep.embedding,
                    "created_at": ep.created_at.isoformat(),
                    "expires_at": ep.expires_at,
                    "metadata": ep.metadata,
                }
            )

        for v in vertex_upserts:
            if v.tenant_id != ctx.tenant_id or v.namespace not in allowed_write_ns:
                raise PermissionError(
                    f"OpenSearch seed write namespace error: {v.namespace}"
                )
            doc_id = f"{v.tenant_id}:{v.vertex_id}"
            bulk_ops.append({"index": {"_index": self.seed_index, "_id": doc_id}})
            bulk_ops.append(v.model_dump())

        if outbox_op is not None:
            bulk_ops.append(
                {"index": {"_index": self.outbox_index, "_id": outbox_op.outbox_id}}
            )
            bulk_ops.append(
                {
                    **outbox_op.model_dump(),
                    "status": "PENDING",
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        if bulk_ops:
            resp = await client.bulk(body=bulk_ops, refresh="wait_for")
            self._assert_bulk_succeeded(resp, "commit_episodes_and_outbox")

    async def hybrid_seed_search(
        self,
        ctx: PlatformTenantContext,
        query_text: str,
        query_embedding: list[float],
        limit: int = 8,
    ) -> list[GraphVertexUpsert]:
        client = self._get_client()
        security_filter = [
            {"term": {"tenant_id": ctx.tenant_id}},
            {"terms": {"namespace": ctx.read_namespaces}},
        ]
        # Execute BM25 lexical search + k-NN vector search and fuse with RRF
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "filter": security_filter,
                    "should": [
                        {
                            "multi_match": {
                                "query": query_text,
                                "fields": ["canonical_name^2.0", "summary"],
                            }
                        },
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": limit * 2,
                                    "filter": {"bool": {"filter": security_filter}},
                                }
                            }
                        },
                    ],
                    "minimum_should_match": 1,
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.seed_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        return [
            GraphVertexUpsert(**{**h["_source"], "embedding": []})
            for h in hits
        ]

    async def search_episodes(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 4,
    ) -> list[EpisodicRecord]:
        client = self._get_client()
        security_filter = [
            {"term": {"tenant_id": ctx.tenant_id}},
            {"term": {"app_name": ctx.app_name}},
            {"term": {"user_id": ctx.user_id}},
        ]
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "filter": security_filter,
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": max(limit * 2, 8),
                                    "filter": {"bool": {"filter": security_filter}},
                                }
                            }
                        }
                    ],
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.episodic_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        return [
            EpisodicRecord(
                **{
                    **h["_source"],
                    "embedding": [],
                    "score": float(h.get("_score") or 0.0),
                }
            )
            for h in hits
        ]

    async def upsert_cue_anchors(
        self, ctx: PlatformTenantContext, cues: Sequence[HarmonicCueAnchorRecord]
    ) -> None:
        if not cues:
            return
        client = self._get_client()
        bulk_ops: list[dict[str, Any]] = []
        for cue in cues:
            if cue.tenant_id != ctx.tenant_id or cue.app_name != ctx.app_name:
                raise PermissionError("OpenSearch cue write tenant/app isolation error")
            doc_id = f"{cue.tenant_id}:{cue.cue_id}"
            merged_ids = list(cue.linked_episode_ids)
            if await client.exists(index=self.cue_index, id=doc_id):
                existing = await client.get(index=self.cue_index, id=doc_id)
                prev_ids = existing.get("_source", {}).get("linked_episode_ids", [])
                merged_ids = list(dict.fromkeys([*prev_ids, *merged_ids]))
            bulk_ops.append({"index": {"_index": self.cue_index, "_id": doc_id}})
            bulk_ops.append(
                cue.model_copy(update={"linked_episode_ids": merged_ids}).model_dump()
            )
        if bulk_ops:
            resp = await client.bulk(body=bulk_ops, refresh="wait_for")
            self._assert_bulk_succeeded(resp, "upsert_cue_anchors")

    async def commit_ingestion_batch(
        self,
        ctx: PlatformTenantContext,
        *,
        episodes: Sequence[EpisodicRecord],
        vertex_upserts: Sequence[GraphVertexUpsert],
        outbox_op: OutboxOperation | None,
        cue_anchors: Sequence[HarmonicCueAnchorRecord] = (),
        reconciliation_patches: Sequence[dict[str, Any]] = (),
        revisions: Sequence[MemoryRevisionRecord] = (),
    ) -> None:
        """
        Commits reconciliation metadata updates, cue unlinks, episodes, seed vertices,
        outbox entries, and cue anchors to OpenSearch with strict tenant checks and
        bulk error verification.
        """
        _ = revisions
        unlink_ids: list[str] = []
        for patch in reconciliation_patches:
            ep_id = str(patch["episode_id"])
            meta_patch = dict(patch.get("metadata_patch") or {})
            if patch.get("status"):
                meta_patch.setdefault("reconciled_status", str(patch["status"]))
            if patch.get("expires_at"):
                meta_patch.setdefault("expires_at", str(patch["expires_at"]))
            await self.patch_episode_metadata(ctx, ep_id, meta_patch)
            if patch.get("unlink_cues"):
                unlink_ids.append(ep_id)
        if unlink_ids:
            await self.unlink_episodes_from_cues(ctx, unlink_ids)
        await self.commit_episodes_and_outbox(ctx, episodes, vertex_upserts, outbox_op)
        if cue_anchors:
            await self.upsert_cue_anchors(ctx, cue_anchors)

    async def list_user_episodes(
        self, ctx: PlatformTenantContext, limit: int = 50
    ) -> list[EpisodicRecord]:
        """Fetches recent user episodes for batch cognitive reconciliation and Memory Inspector."""
        client = self._get_client()
        body = {
            "size": limit,
            "sort": [{"created_at": {"order": "desc"}}],
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": ctx.tenant_id}},
                        {"term": {"app_name": ctx.app_name}},
                        {"term": {"user_id": ctx.user_id}},
                    ]
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.episodic_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        out: list[EpisodicRecord] = []
        for h in hits:
            src = dict(h["_source"])
            meta = dict(src.get("metadata") or {})
            out.append(
                EpisodicRecord(
                    **{
                        **src,
                        "embedding": [],
                        "expires_at": src.get("expires_at") or meta.get("expires_at"),
                        "metadata": meta,
                    }
                )
            )
        return out

    async def patch_episode_metadata(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        metadata_patch: dict[str, Any],
    ) -> str | None:
        """Merges `metadata_patch` onto an existing user episode after verifying tenant ownership."""
        client = self._get_client()
        if not await client.exists(index=self.episodic_index, id=episode_id):
            return None
        existing = await client.get(index=self.episodic_index, id=episode_id)
        src = existing.get("_source", {})
        if src.get("tenant_id") != ctx.tenant_id or src.get("user_id") != ctx.user_id:
            raise PermissionError("OpenSearch episode patch tenant/user isolation error")
        merged_meta = {**dict(src.get("metadata") or {}), **metadata_patch}
        doc_update: dict[str, Any] = {"metadata": merged_meta}
        if "expires_at" in metadata_patch:
            doc_update["expires_at"] = metadata_patch["expires_at"]
        await client.update(
            index=self.episodic_index,
            id=episode_id,
            body={"doc": doc_update},
            refresh="wait_for",
        )
        return str(src.get("content_text") or "")

    async def update_user_episode(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        content_text: str,
        embedding: list[float],
        metadata_patch: dict[str, Any] | None = None,
    ) -> str | None:
        """Updates a user episode's text, embedding, and metadata after verifying tenant/user ownership."""
        client = self._get_client()
        if not await client.exists(index=self.episodic_index, id=episode_id):
            return None
        existing = await client.get(index=self.episodic_index, id=episode_id)
        src = existing.get("_source", {})
        if src.get("tenant_id") != ctx.tenant_id or src.get("user_id") != ctx.user_id:
            return None
        prev_text = str(src.get("content_text") or "")
        merged_meta = {**dict(src.get("metadata") or {}), **(metadata_patch or {})}
        await client.update(
            index=self.episodic_index,
            id=episode_id,
            body={
                "doc": {
                    "content_text": content_text,
                    "embedding": embedding,
                    "metadata": merged_meta,
                }
            },
            refresh="wait_for",
        )
        return prev_text

    async def delete_user_episode(
        self, ctx: PlatformTenantContext, episode_id: str
    ) -> str | None:
        """Deletes a single user episode after verifying tenant/user ownership and returns prior text."""
        client = self._get_client()
        if not await client.exists(index=self.episodic_index, id=episode_id):
            return None
        existing = await client.get(index=self.episodic_index, id=episode_id)
        src = existing.get("_source", {})
        if src.get("tenant_id") != ctx.tenant_id or src.get("user_id") != ctx.user_id:
            return None
        prev_text = str(src.get("content_text") or "")
        await client.delete(index=self.episodic_index, id=episode_id, refresh="wait_for")
        return prev_text

    async def search_cue_anchors(
        self,
        ctx: PlatformTenantContext,
        query_embedding: list[float],
        limit: int = 8,
        min_similarity: float = 0.0,
    ) -> list[tuple[HarmonicCueAnchorRecord, float]]:
        client = self._get_client()
        security_filter = [
            {"term": {"tenant_id": ctx.tenant_id}},
            {"term": {"app_name": ctx.app_name}},
            {"term": {"user_id": ctx.user_id}},
        ]
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "filter": security_filter,
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": max(limit * 2, 8),
                                    "filter": {"bool": {"filter": security_filter}},
                                }
                            }
                        }
                    ],
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.cue_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        out: list[tuple[HarmonicCueAnchorRecord, float]] = []
        for h in hits:
            sim = float(h.get("_score") or 0.0)
            if sim >= min_similarity:
                out.append(
                    (HarmonicCueAnchorRecord(**{**h["_source"], "embedding": []}), sim)
                )
        return out

    async def get_cue_anchors_by_texts(
        self, ctx: PlatformTenantContext, cue_texts: Sequence[str]
    ) -> list[HarmonicCueAnchorRecord]:
        if not cue_texts:
            return []
        client = self._get_client()
        cids = [
            HarmonicCueAnchorRecord.deterministic_id(
                ctx.tenant_id, ctx.app_name, ctx.user_id, ct
            )
            for ct in cue_texts
        ]
        body = {
            "size": len(cids),
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": ctx.tenant_id}},
                        {"term": {"app_name": ctx.app_name}},
                        {"term": {"user_id": ctx.user_id}},
                        {"terms": {"cue_id": cids}},
                    ]
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.cue_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        return [
            HarmonicCueAnchorRecord(**{**h["_source"], "embedding": []}) for h in hits
        ]

    async def get_episodes_by_ids(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> list[EpisodicRecord]:
        if not episode_ids:
            return []
        client = self._get_client()
        body = {
            "size": len(episode_ids),
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": ctx.tenant_id}},
                        {"term": {"app_name": ctx.app_name}},
                        {"term": {"user_id": ctx.user_id}},
                        {"terms": {"episode_id": list(episode_ids)}},
                    ]
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.episodic_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        return [EpisodicRecord(**{**h["_source"], "embedding": []}) for h in hits]

    async def hybrid_lexical_episodes(
        self, ctx: PlatformTenantContext, query_text: str, limit: int = 8
    ) -> list[EpisodicRecord]:
        if not query_text.strip():
            return []
        client = self._get_client()
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": ctx.tenant_id}},
                        {"term": {"app_name": ctx.app_name}},
                        {"term": {"user_id": ctx.user_id}},
                    ],
                    "must": [
                        {
                            "multi_match": {
                                "query": query_text,
                                "fields": [
                                    "primary_abstraction^2.0",
                                    "cue_anchors^1.5",
                                    "content_text",
                                ],
                            }
                        }
                    ],
                }
            },
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.episodic_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        return [
            EpisodicRecord(
                **{
                    **h["_source"],
                    "embedding": [],
                    "score": float(h.get("_score") or 0.0),
                }
            )
            for h in hits
        ]

    async def unlink_episodes_from_cues(
        self, ctx: PlatformTenantContext, episode_ids: Sequence[str]
    ) -> None:
        rm = set(episode_ids)
        if not rm:
            return
        client = self._get_client()
        body = {
            "size": 500,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": ctx.tenant_id}},
                        {"term": {"app_name": ctx.app_name}},
                        {"term": {"user_id": ctx.user_id}},
                        {"terms": {"linked_episode_ids": list(rm)}},
                    ]
                }
            },
        }
        resp = await client.search(index=self.cue_index, body=body)
        for h in resp.get("hits", {}).get("hits", []):
            doc_id = h["_id"]
            rem = [
                eid
                for eid in h["_source"].get("linked_episode_ids", [])
                if eid not in rm
            ]
            if not rem:
                await client.delete(index=self.cue_index, id=doc_id, refresh="wait_for")
            else:
                await client.update(
                    index=self.cue_index,
                    id=doc_id,
                    body={"doc": {"linked_episode_ids": rem}},
                    refresh="wait_for",
                )

    async def fetch_pending_outbox(self, batch_size: int = 25) -> list[OutboxOperation]:
        client = self._get_client()
        body = {
            "size": batch_size,
            "sort": [{"created_at": {"order": "asc"}}],
            "query": {
                "bool": {
                    "filter": [
                        {"terms": {"status": ["PENDING", "RETRY"]}},
                        {"range": {"attempts": {"lt": 5}}},
                    ]
                }
            },
        }
        resp = await client.search(index=self.outbox_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        return [
            OutboxOperation(
                outbox_id=h["_source"]["outbox_id"],
                tenant_id=h["_source"]["tenant_id"],
                operation_type=h["_source"]["operation_type"],
                payload=h["_source"]["payload"],
                attempts=h["_source"].get("attempts", 0),
            )
            for h in hits
        ]

    async def mark_outbox_processed(self, outbox_id: str) -> None:
        client = self._get_client()
        await client.update(
            index=self.outbox_index,
            id=outbox_id,
            body={
                "doc": {
                    "status": "PROCESSED",
                    "processed_at": datetime.now(timezone.utc).isoformat(),
                }
            },
            refresh="wait_for",
        )

    async def mark_outbox_failed(self, outbox_id: str, error_msg: str) -> None:
        client = self._get_client()
        await client.update(
            index=self.outbox_index,
            id=outbox_id,
            body={
                "script": {
                    "source": """
                        ctx._source.attempts += 1;
                        ctx._source.last_error = params.err;
                        ctx._source.status = (ctx._source.attempts >= 5) ? 'DEAD_LETTER' : 'RETRY';
                    """,
                    "lang": "painless",
                    "params": {"err": error_msg[:500]},
                }
            },
            refresh="wait_for",
        )

    async def purge_user_data(self, ctx: PlatformTenantContext) -> list[str]:
        client = self._get_client()
        query = {
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"tenant_id": ctx.tenant_id}},
                        {"term": {"user_id": ctx.user_id}},
                    ]
                }
            },
            "_source": ["episode_id"],
            "size": 1000,
        }
        resp = await client.search(index=self.episodic_index, body=query)
        hits = resp.get("hits", {}).get("hits", [])
        episode_ids = [h["_source"]["episode_id"] for h in hits]
        if episode_ids:
            await client.delete_by_query(
                index=self.episodic_index,
                body={
                    "query": {
                        "bool": {
                            "filter": [
                                {"term": {"tenant_id": ctx.tenant_id}},
                                {"term": {"user_id": ctx.user_id}},
                                {"terms": {"episode_id": episode_ids}},
                            ]
                        }
                    }
                },
                refresh=True,
            )
        if await client.indices.exists(index=self.cue_index):
            await client.delete_by_query(
                index=self.cue_index,
                body={
                    "query": {
                        "bool": {
                            "filter": [
                                {"term": {"tenant_id": ctx.tenant_id}},
                                {"term": {"user_id": ctx.user_id}},
                            ]
                        }
                    }
                },
                refresh=True,
            )
        return episode_ids

    async def upsert_semantic_seeds(
        self,
        ctx: PlatformTenantContext,
        vertex_upserts: Sequence[GraphVertexUpsert],
    ) -> None:
        if not vertex_upserts:
            return
        client = self._get_client()
        bulk_ops: list[dict[str, Any]] = []
        for v in vertex_upserts:
            if v.tenant_id != ctx.tenant_id:
                raise PermissionError("OpenSearch semantic seed write tenant isolation error")
            doc_id = f"{v.tenant_id}:{v.vertex_id}"
            bulk_ops.append({"index": {"_index": self.seed_index, "_id": doc_id}})
            bulk_ops.append(v.model_dump())
        resp = await client.bulk(body=bulk_ops, refresh="wait_for")
        self._assert_bulk_succeeded(resp, "upsert_semantic_seeds")

    async def list_namespace_seeds(
        self,
        ctx: PlatformTenantContext,
        namespace: str,
        limit: int = 200,
    ) -> list[GraphVertexUpsert]:
        client = self._get_client()
        resp = await client.search(
            index=self.seed_index,
            body={
                "size": limit,
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"tenant_id": ctx.tenant_id}},
                            {"term": {"namespace": namespace}},
                        ]
                    }
                },
                "_source": {"excludes": ["embedding"]},
            },
        )
        hits = resp.get("hits", {}).get("hits", [])
        return [
            GraphVertexUpsert(
                **{
                    **h["_source"],
                    "embedding": [],
                }
            )
            for h in hits
        ]

    async def update_seed_dossier(
        self,
        tenant_id: str,
        vertex_id: str,
        dossier_summary: str,
        embedding: list[float] | None = None,
    ) -> bool:
        client = self._get_client()
        doc_id = f"{tenant_id}:{vertex_id}"
        if not await client.exists(index=self.seed_index, id=doc_id):
            return False
        doc_patch: dict[str, Any] = {
            "summary": dossier_summary,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        if embedding:
            doc_patch["embedding"] = list(embedding)
        await client.update(
            index=self.seed_index,
            id=doc_id,
            body={"doc": doc_patch},
            refresh="wait_for",
        )
        return True

    async def purge_user_semantic_seeds(self, ctx: PlatformTenantContext) -> int:
        client = self._get_client()
        user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"
        if not await client.indices.exists(index=self.seed_index):
            return 0
        resp = await client.delete_by_query(
            index=self.seed_index,
            body={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"tenant_id": ctx.tenant_id}},
                            {"term": {"namespace": user_ns}},
                        ]
                    }
                }
            },
            refresh=True,
        )
        return int((resp or {}).get("deleted", 0))
