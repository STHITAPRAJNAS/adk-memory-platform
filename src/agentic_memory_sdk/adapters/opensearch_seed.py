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
        self._client_expires_at: float = 0.0
        self._retired_clients: list[Any] = []
        self._bg_close_tasks: set[Any] = set()
        import os as _os
        import uuid as _uuid

        self._worker_id: str = f"os_pod_{_os.getpid()}_{_uuid.uuid4().hex[:8]}"

    @staticmethod
    async def _delayed_close_client(old_cli: Any, delay_sec: float = 5.0) -> None:
        import asyncio as _asyncio

        try:
            await _asyncio.sleep(delay_sec)
            if hasattr(old_cli, "close"):
                await old_cli.close()
        except Exception:
            pass

    def _get_client(self):
        import asyncio as _asyncio
        import time as _time

        now_mono = _time.monotonic()
        needs_refresh = (
            self._client is None
            or (
                self.aws_auth_provider is not None
                and self._client_expires_at > 0.0
                and now_mono >= self._client_expires_at
            )
        )
        if needs_refresh:
            from opensearchpy import AsyncOpenSearch

            old_client = self._client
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
                ttl = max(
                    60,
                    int(getattr(self.aws_auth_provider, "token_ttl_sec", 900))
                    - int(getattr(self.aws_auth_provider, "refresh_margin_sec", 120)),
                )
                self._client_expires_at = now_mono + ttl

            self._client = AsyncOpenSearch(
                hosts=self.hosts,
                http_auth=resolved_auth,
                use_ssl=self.use_ssl,
                verify_certs=self.use_ssl,
                timeout=15,
                max_retries=2,
                retry_on_timeout=True,
            )
            if old_client is not None:
                try:
                    loop = _asyncio.get_running_loop()
                    bg_task = loop.create_task(self._delayed_close_client(old_client))
                    self._bg_close_tasks.add(bg_task)
                    bg_task.add_done_callback(self._bg_close_tasks.discard)
                except RuntimeError:
                    self._retired_clients.append(old_client)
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
                        "reconciled_status": {"type": "keyword"},
                        "archived_at": {"type": "keyword"},
                        "access_count": {"type": "integer"},
                        "last_accessed_at": {"type": "keyword"},
                        "importance_score": {"type": "double"},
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
        allowed_write_ns = {
            ctx.write_namespace,
            ctx.app_private_namespace,
            ctx.user_private_namespace,
        }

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
                    "reconciled_status": str(ep.metadata.get("reconciled_status") or ""),
                    "archived_at": ep.metadata.get("archived_at"),
                    "access_count": ep.access_count,
                    "last_accessed_at": ep.last_accessed_at,
                    "importance_score": ep.importance_score,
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
        not_archived = [{"term": {"reconciled_status": "ARCHIVED_ACT_R"}}]
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "filter": security_filter,
                    "must_not": not_archived,
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": max(limit * 2, 8),
                                    "filter": {
                                        "bool": {
                                            "filter": security_filter,
                                            "must_not": not_archived,
                                        }
                                    },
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
            if (h.get("_source", {}).get("metadata") or {}).get("reconciled_status")
            != "ARCHIVED_ACT_R"
        ]

    async def upsert_cue_anchors(
        self, ctx: PlatformTenantContext, cues: Sequence[HarmonicCueAnchorRecord]
    ) -> None:
        if not cues:
            return
        client = self._get_client()
        bulk_ops: list[dict[str, Any]] = []
        for cue in cues:
            if (
                cue.tenant_id != ctx.tenant_id
                or cue.app_name != ctx.app_name
                or cue.user_id != ctx.user_id
            ):
                raise PermissionError("OpenSearch cue write tenant/app/user isolation error")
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
        self,
        ctx: PlatformTenantContext,
        limit: int = 50,
        *,
        include_archived: bool = False,
    ) -> list[EpisodicRecord]:
        """Fetches recent user episodes for batch cognitive reconciliation and Memory Inspector."""
        client = self._get_client()
        bool_query: dict[str, Any] = {
            "filter": [
                {"term": {"tenant_id": ctx.tenant_id}},
                {"term": {"app_name": ctx.app_name}},
                {"term": {"user_id": ctx.user_id}},
            ]
        }
        if not include_archived:
            bool_query["must_not"] = [{"term": {"reconciled_status": "ARCHIVED_ACT_R"}}]
        body = {
            "size": limit,
            "sort": [{"created_at": {"order": "desc"}}],
            "query": {"bool": bool_query},
            "_source": {"excludes": ["embedding"]},
        }
        resp = await client.search(index=self.episodic_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        out: list[EpisodicRecord] = []
        for h in hits:
            src = dict(h["_source"])
            meta = dict(src.get("metadata") or {})
            if not include_archived and meta.get("reconciled_status") == "ARCHIVED_ACT_R":
                continue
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
        """Atomically merges `metadata_patch` onto an existing user episode using OCC (`if_seq_no`/`if_primary_term`)."""
        client = self._get_client()
        for _attempt in range(6):
            if not await client.exists(index=self.episodic_index, id=episode_id):
                return None
            existing = await client.get(index=self.episodic_index, id=episode_id)
            src = existing.get("_source", {})
            if (
                src.get("tenant_id") != ctx.tenant_id
                or src.get("app_name") != ctx.app_name
                or src.get("user_id") != ctx.user_id
            ):
                raise PermissionError(
                    "OpenSearch episode patch tenant/app/user isolation error"
                )
            merged_meta = {**dict(src.get("metadata") or {}), **metadata_patch}
            if "expires_at" in metadata_patch and metadata_patch["expires_at"] is None:
                merged_meta.pop("expires_at", None)
            doc_update: dict[str, Any] = {"metadata": merged_meta}
            if "primary_abstraction" in metadata_patch:
                doc_update["primary_abstraction"] = str(
                    metadata_patch["primary_abstraction"] or ""
                )
            if "cue_anchors" in metadata_patch:
                doc_update["cue_anchors"] = list(metadata_patch["cue_anchors"] or [])
            if "expires_at" in metadata_patch:
                doc_update["expires_at"] = metadata_patch["expires_at"]
            if "reconciled_status" in metadata_patch:
                doc_update["reconciled_status"] = str(
                    metadata_patch["reconciled_status"] or ""
                )
            if "archived_at" in metadata_patch:
                doc_update["archived_at"] = metadata_patch["archived_at"]
            if (
                "access_count" in metadata_patch
                and isinstance(metadata_patch["access_count"], (int, float))
                and not isinstance(metadata_patch["access_count"], bool)
            ):
                doc_update["access_count"] = max(1, int(metadata_patch["access_count"]))
            if (
                "last_accessed_at" in metadata_patch
                and metadata_patch["last_accessed_at"] is not None
            ):
                doc_update["last_accessed_at"] = str(metadata_patch["last_accessed_at"])
            if (
                "importance_score" in metadata_patch
                and isinstance(metadata_patch["importance_score"], (int, float))
                and not isinstance(metadata_patch["importance_score"], bool)
            ):
                doc_update["importance_score"] = min(
                    1.0, max(0.0, float(metadata_patch["importance_score"]))
                )
            upd_kwargs: dict[str, Any] = {
                "index": self.episodic_index,
                "id": episode_id,
                "body": {"doc": doc_update},
                "refresh": "wait_for",
            }
            if "_seq_no" in existing and "_primary_term" in existing:
                upd_kwargs["if_seq_no"] = existing["_seq_no"]
                upd_kwargs["if_primary_term"] = existing["_primary_term"]
            try:
                await client.update(**upd_kwargs)
                return str(src.get("content_text") or "")
            except Exception as exc:
                if getattr(exc, "status_code", None) == 409:
                    continue
                raise
        raise RuntimeError(
            f"OpenSearch OCC conflict limit exceeded patching episode '{episode_id}'"
        )

    async def update_user_episode(
        self,
        ctx: PlatformTenantContext,
        episode_id: str,
        content_text: str,
        embedding: list[float],
        metadata_patch: dict[str, Any] | None = None,
    ) -> str | None:
        """Updates a user episode's text, embedding, and derived metadata using OCC (`if_seq_no`/`if_primary_term`)."""
        from ..act_r import _is_finite_number

        client = self._get_client()
        for _attempt in range(6):
            if not await client.exists(index=self.episodic_index, id=episode_id):
                return None
            existing = await client.get(index=self.episodic_index, id=episode_id)
            src = existing.get("_source", {})
            if (
                src.get("tenant_id") != ctx.tenant_id
                or src.get("app_name") != ctx.app_name
                or src.get("user_id") != ctx.user_id
            ):
                return None
            prev_text = str(src.get("content_text") or "")
            patch = dict(metadata_patch or {})
            remove_keys = patch.pop("__delete_metadata_keys__", None)
            merged_meta = {**dict(src.get("metadata") or {}), **patch}
            if isinstance(remove_keys, (list, tuple, set)):
                for rk in remove_keys:
                    merged_meta.pop(str(rk), None)
            doc_update: dict[str, Any] = {
                "content_text": content_text,
                "embedding": embedding,
                "metadata": merged_meta,
            }
            if "primary_abstraction" in patch:
                doc_update["primary_abstraction"] = str(patch["primary_abstraction"] or "")
            if "cue_anchors" in patch:
                doc_update["cue_anchors"] = list(patch["cue_anchors"] or [])
            if "expires_at" in patch:
                doc_update["expires_at"] = patch["expires_at"]
            elif remove_keys and "expires_at" in remove_keys:
                doc_update["expires_at"] = None
            if "reconciled_status" in patch:
                doc_update["reconciled_status"] = str(patch["reconciled_status"] or "")
            elif remove_keys and "reconciled_status" in remove_keys:
                doc_update["reconciled_status"] = ""
            if "archived_at" in patch:
                doc_update["archived_at"] = patch["archived_at"]
            elif remove_keys and "archived_at" in remove_keys:
                doc_update["archived_at"] = None
            if "importance_score" in patch and _is_finite_number(patch["importance_score"]):
                doc_update["importance_score"] = min(
                    1.0, max(0.0, float(patch["importance_score"]))
                )
            update_kwargs: dict[str, Any] = {
                "index": self.episodic_index,
                "id": episode_id,
                "body": {"doc": doc_update},
                "refresh": "wait_for",
            }
            if "_seq_no" in existing and "_primary_term" in existing:
                update_kwargs["if_seq_no"] = existing["_seq_no"]
                update_kwargs["if_primary_term"] = existing["_primary_term"]
            try:
                await client.update(**update_kwargs)
                return prev_text
            except Exception as exc:
                status = getattr(exc, "status_code", None)
                if status == 409 or "version_conflict_engine_exception" in str(exc).lower():
                    continue
                raise
        raise RuntimeError(
            f"OpenSearch OCC conflict limit exceeded updating episode '{episode_id}'"
        )

    async def delete_user_episode(
        self, ctx: PlatformTenantContext, episode_id: str
    ) -> str | None:
        """Deletes a single user episode after verifying tenant/app/user ownership and returns prior text."""
        client = self._get_client()
        if not await client.exists(index=self.episodic_index, id=episode_id):
            return None
        existing = await client.get(index=self.episodic_index, id=episode_id)
        src = existing.get("_source", {})
        if (
            src.get("tenant_id") != ctx.tenant_id
            or src.get("app_name") != ctx.app_name
            or src.get("user_id") != ctx.user_id
        ):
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
        not_archived = [{"term": {"reconciled_status": "ARCHIVED_ACT_R"}}]
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "filter": security_filter,
                    "must_not": not_archived,
                    "must": [
                        {
                            "knn": {
                                "embedding": {
                                    "vector": query_embedding,
                                    "k": max(limit * 2, 8),
                                    "filter": {
                                        "bool": {
                                            "filter": security_filter,
                                            "must_not": not_archived,
                                        }
                                    },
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
                    "must_not": [{"term": {"reconciled_status": "ARCHIVED_ACT_R"}}],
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
            if (h.get("_source", {}).get("metadata") or {}).get("reconciled_status")
            != "ARCHIVED_ACT_R"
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

    async def fetch_pending_outbox(
        self, batch_size: int = 25, lease_sec: int = 60
    ) -> list[OutboxOperation]:
        from datetime import timedelta

        client = self._get_client()
        now_dt = datetime.now(timezone.utc)
        now_iso = now_dt.isoformat()
        lease_iso = (now_dt + timedelta(seconds=max(5, int(lease_sec)))).isoformat()
        body = {
            "seq_no_primary_term": True,
            "size": batch_size * 2,
            "sort": [{"created_at": {"order": "asc"}}],
            "query": {
                "bool": {
                    "filter": [
                        {"terms": {"status": ["PENDING", "RETRY", "PROCESSING"]}},
                        {"range": {"attempts": {"lt": 5}}},
                    ]
                }
            },
        }
        resp = await client.search(index=self.outbox_index, body=body)
        hits = resp.get("hits", {}).get("hits", [])
        claimed: list[OutboxOperation] = []
        for h in hits:
            if len(claimed) >= batch_size:
                break
            src = h.get("_source", {})
            st = src.get("status", "PENDING")
            if st == "PROCESSING":
                lu = src.get("locked_until")
                if lu and str(lu) > now_iso:
                    continue
            else:
                nra = src.get("next_retry_at")
                if nra and str(nra) > now_iso:
                    continue
            upd_kwargs: dict[str, Any] = {
                "index": self.outbox_index,
                "id": h["_id"],
                "body": {
                    "doc": {
                        "status": "PROCESSING",
                        "locked_until": lease_iso,
                        "locked_by": self._worker_id,
                    }
                },
                "refresh": "wait_for",
            }
            if "_seq_no" in h and "_primary_term" in h:
                upd_kwargs["if_seq_no"] = h["_seq_no"]
                upd_kwargs["if_primary_term"] = h["_primary_term"]
            try:
                await client.update(**upd_kwargs)
            except Exception:
                continue
            claimed.append(
                OutboxOperation(
                    outbox_id=src["outbox_id"],
                    tenant_id=src["tenant_id"],
                    operation_type=src["operation_type"],
                    payload=src["payload"],
                    status="PROCESSING",
                    attempts=int(src.get("attempts") or 0),
                    last_error=src.get("last_error"),
                )
            )
        return claimed

    async def mark_outbox_processed(self, outbox_id: str) -> None:
        client = self._get_client()
        await client.update(
            index=self.outbox_index,
            id=outbox_id,
            body={
                "script": {
                    "source": """
                        if (ctx._source.locked_by != null && ctx._source.locked_by != params.worker) { ctx.op = 'noop'; return; }
                        ctx._source.status = 'PROCESSED';
                        ctx._source.locked_until = null;
                        ctx._source.locked_by = null;
                        ctx._source.next_retry_at = null;
                        ctx._source.processed_at = params.now;
                    """,
                    "lang": "painless",
                    "params": {
                        "worker": self._worker_id,
                        "now": datetime.now(timezone.utc).isoformat(),
                    },
                }
            },
            refresh="wait_for",
        )

    async def mark_outbox_failed(self, outbox_id: str, error_msg: str) -> None:
        from datetime import timedelta

        client = self._get_client()
        next_retry_iso = (datetime.now(timezone.utc) + timedelta(seconds=4)).isoformat()
        await client.update(
            index=self.outbox_index,
            id=outbox_id,
            body={
                "script": {
                    "source": """
                        if (ctx._source.status == 'PROCESSED') { ctx.op = 'noop'; return; }
                        if (ctx._source.locked_by != null && ctx._source.locked_by != params.worker) { ctx.op = 'noop'; return; }
                        int att = (ctx._source.attempts == null ? 0 : ctx._source.attempts) + 1;
                        ctx._source.attempts = att;
                        ctx._source.last_error = params.err;
                        ctx._source.locked_until = null;
                        ctx._source.locked_by = null;
                        if (att >= 5) {
                            ctx._source.status = 'DEAD_LETTER';
                            ctx._source.next_retry_at = null;
                        } else {
                            ctx._source.status = 'RETRY';
                            ctx._source.next_retry_at = params.nra;
                        }
                    """,
                    "lang": "painless",
                    "params": {
                        "err": error_msg[:500],
                        "worker": self._worker_id,
                        "nra": next_retry_iso,
                    },
                }
            },
            refresh="wait_for",
        )

    async def peek_pending_outbox(
        self, batch_size: int = 50, tenant_id: str = "*"
    ) -> list[OutboxOperation]:
        client = self._get_client()
        if not await client.indices.exists(index=self.outbox_index):
            return []
        filters: list[dict[str, Any]] = [
            {"terms": {"status": ["PENDING", "RETRY", "PROCESSING", "DEAD_LETTER"]}}
        ]
        if tenant_id != "*":
            filters.append({"term": {"tenant_id": tenant_id}})
        resp = await client.search(
            index=self.outbox_index,
            body={
                "size": batch_size,
                "sort": [{"created_at": {"order": "asc"}}],
                "query": {"bool": {"filter": filters}},
            },
        )
        hits = resp.get("hits", {}).get("hits", [])
        return [
            OutboxOperation(
                outbox_id=h["_source"]["outbox_id"],
                tenant_id=h["_source"]["tenant_id"],
                operation_type=h["_source"]["operation_type"],
                payload=h["_source"]["payload"],
                status=h["_source"].get("status", "PENDING"),
                attempts=h["_source"].get("attempts", 0),
                last_error=h["_source"].get("last_error"),
            )
            for h in hits
        ]

    async def replay_dead_letter_outbox(
        self, tenant_id: str = "*", limit: int = 100
    ) -> int:
        client = self._get_client()
        if not await client.indices.exists(index=self.outbox_index):
            return 0
        filters: list[dict[str, Any]] = [{"term": {"status": "DEAD_LETTER"}}]
        if tenant_id != "*":
            filters.append({"term": {"tenant_id": tenant_id}})
        resp = await client.search(
            index=self.outbox_index,
            body={"size": limit, "query": {"bool": {"filter": filters}}},
        )
        hits = resp.get("hits", {}).get("hits", [])
        for h in hits:
            await client.update(
                index=self.outbox_index,
                id=h["_id"],
                body={"doc": {"status": "PENDING", "attempts": 0}},
                refresh="wait_for",
            )
        return len(hits)

    async def purge_user_data(self, ctx: PlatformTenantContext) -> list[str]:
        """
        Paginates without any 1,000-document cap to collect all `episode_id`s for
        lineage cascading, then performs unconditional `delete_by_query` across
        `episodic_index`, `cue_index`, and pending `outbox_index`.
        """
        from ..security import get_current_principal

        principal = get_current_principal()
        restrict_to_app = bool(
            principal is not None and principal.allowed_apps is not None
        )
        client = self._get_client()
        episode_ids: list[str] = []
        user_filter: list[dict[str, Any]] = [
            {"term": {"tenant_id": ctx.tenant_id}},
            {"term": {"user_id": ctx.user_id}},
        ]
        if restrict_to_app:
            user_filter.append({"term": {"app_name": ctx.app_name}})
        if await client.indices.exists(index=self.episodic_index):
            search_after: list[Any] | None = None
            while True:
                body: dict[str, Any] = {
                    "query": {"bool": {"filter": user_filter}},
                    "_source": ["episode_id"],
                    "sort": [{"episode_id": "asc"}],
                    "size": 1000,
                }
                if search_after is not None:
                    body["search_after"] = search_after
                resp = await client.search(index=self.episodic_index, body=body)
                hits = resp.get("hits", {}).get("hits", [])
                if not hits:
                    break
                for h in hits:
                    episode_ids.append(str(h["_source"]["episode_id"]))
                if len(hits) < 1000:
                    break
                next_cursor = hits[-1].get("sort")
                if not next_cursor or next_cursor == search_after:
                    break
                search_after = next_cursor

            await client.delete_by_query(
                index=self.episodic_index,
                body={"query": {"bool": {"filter": user_filter}}},
                refresh=True,
            )

        if await client.indices.exists(index=self.cue_index):
            await client.delete_by_query(
                index=self.cue_index,
                body={"query": {"bool": {"filter": user_filter}}},
                refresh=True,
            )

        if await client.indices.exists(index=self.outbox_index):
            ep_set = set(episode_ids)
            user_ns = f"user:{ctx.tenant_id}:{ctx.user_id}"
            ob_search_after: list[Any] | None = None
            to_del_ob_ids: list[str] = []
            while True:
                ob_body: dict[str, Any] = {
                    "size": 500,
                    "sort": [{"outbox_id": "asc"}],
                    "query": {
                        "bool": {
                            "filter": [
                                {"term": {"tenant_id": ctx.tenant_id}},
                                {"terms": {"status": ["PENDING", "RETRY", "PROCESSING", "DEAD_LETTER"]}},
                            ]
                        }
                    },
                }
                if ob_search_after is not None:
                    ob_body["search_after"] = ob_search_after
                out_resp = await client.search(index=self.outbox_index, body=ob_body)
                ob_hits = out_resp.get("hits", {}).get("hits", [])
                if not ob_hits:
                    break
                for h in ob_hits:
                    pl = h.get("_source", {}).get("payload") or {}
                    edges = pl.get("edges") or []
                    verts = pl.get("vertices") or []
                    if restrict_to_app:
                        matches_ob = (
                            (pl.get("user_id") == ctx.user_id and pl.get("app_name") == ctx.app_name)
                            or any(
                                e.get("source_episode_id") in ep_set
                                or (e.get("user_id") == ctx.user_id and e.get("source_app") == ctx.app_name)
                                for e in edges
                            )
                        )
                    else:
                        matches_ob = (
                            pl.get("user_id") == ctx.user_id
                            or any(
                                e.get("user_id") == ctx.user_id or e.get("source_episode_id") in ep_set
                                for e in edges
                            )
                            or any(v.get("namespace") == user_ns for v in verts)
                        )
                    if matches_ob:
                        to_del_ob_ids.append(str(h["_id"]))
                if len(ob_hits) < 500:
                    break
                next_ob_cur = ob_hits[-1].get("sort")
                if not next_ob_cur or next_ob_cur == ob_search_after:
                    break
                ob_search_after = next_ob_cur
            for ob_doc_id in to_del_ob_ids:
                if await client.exists(index=self.outbox_index, id=ob_doc_id):
                    await client.delete(
                        index=self.outbox_index, id=ob_doc_id, refresh="wait_for"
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

    async def list_episodes_for_maintenance(
        self, tenant_id: str | None = None
    ) -> list[EpisodicRecord]:
        client = self._get_client()
        if not await client.indices.exists(index=self.episodic_index):
            return []
        query_obj: dict[str, Any] = (
            {"bool": {"filter": [{"term": {"tenant_id": tenant_id}}]}}
            if tenant_id and tenant_id != "*"
            else {"match_all": {}}
        )
        out: list[EpisodicRecord] = []
        search_after: list[Any] | None = None
        while True:
            body: dict[str, Any] = {
                "size": 500,
                "sort": [{"created_at": {"order": "asc"}}, {"episode_id": {"order": "asc"}}],
                "query": query_obj,
                "_source": {"excludes": ["embedding"]},
            }
            if search_after is not None:
                body["search_after"] = search_after
            resp = await client.search(index=self.episodic_index, body=body)
            hits = resp.get("hits", {}).get("hits", [])
            if not hits:
                break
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
            if len(hits) < 500:
                break
            next_cursor = hits[-1].get("sort")
            if not next_cursor or next_cursor == search_after:
                break
            search_after = next_cursor
        return out

    async def delete_episodes_by_ids(
        self, tenant_id: str, episode_ids: Sequence[str]
    ) -> int:
        if not episode_ids:
            return 0
        client = self._get_client()
        if not await client.indices.exists(index=self.episodic_index):
            return 0
        resp = await client.delete_by_query(
            index=self.episodic_index,
            body={
                "query": {
                    "bool": {
                        "filter": [
                            {"term": {"tenant_id": tenant_id}},
                            {"terms": {"episode_id": list(episode_ids)}},
                        ]
                    }
                }
            },
            refresh=True,
        )
        return int((resp or {}).get("deleted", 0))

    async def clear_extraction_pending_flag(
        self, tenant_id: str, episode_ids: Sequence[str]
    ) -> int:
        if not episode_ids:
            return 0
        client = self._get_client()
        updated = 0
        for eid in episode_ids:
            if not await client.exists(index=self.episodic_index, id=eid):
                continue
            existing = await client.get(index=self.episodic_index, id=eid)
            src = existing.get("_source", {})
            if src.get("tenant_id") != tenant_id:
                continue
            meta = dict(src.get("metadata") or {})
            if meta.pop("extraction_pending", None) is not None:
                await client.update(
                    index=self.episodic_index,
                    id=eid,
                    body={"doc": {"metadata": meta}},
                    refresh="wait_for",
                )
                updated += 1
        return updated

    async def record_episode_access(
        self,
        ctx: PlatformTenantContext,
        episode_ids: Sequence[str],
        accessed_at_iso: str | None = None,
    ) -> int:
        from ..act_r import ActRActivationEngine

        if not episode_ids:
            return 0
        client = self._get_client()
        updated = 0
        for eid in dict.fromkeys(eid for eid in episode_ids if eid):
            for _attempt in range(6):
                if not await client.exists(index=self.episodic_index, id=eid):
                    break
                existing = await client.get(index=self.episodic_index, id=eid)
                src = existing.get("_source", {})
                if (
                    src.get("tenant_id") != ctx.tenant_id
                    or src.get("app_name") != ctx.app_name
                    or src.get("user_id") != ctx.user_id
                ):
                    break
                meta = dict(src.get("metadata") or {})
                new_cnt, acc_iso, _ts_list, patch = ActRActivationEngine.build_rehearsal_patch(
                    existing_metadata=meta,
                    created_at=src.get("created_at"),
                    existing_access_count=int(
                        src.get("access_count") or meta.get("access_count") or 1
                    ),
                    accessed_at=accessed_at_iso,
                )
                meta.update(patch)
                upd_kwargs: dict[str, Any] = {
                    "index": self.episodic_index,
                    "id": eid,
                    "body": {
                        "doc": {
                            "access_count": new_cnt,
                            "last_accessed_at": acc_iso,
                            "metadata": meta,
                        }
                    },
                    "refresh": "wait_for",
                }
                if "_seq_no" in existing and "_primary_term" in existing:
                    upd_kwargs["if_seq_no"] = existing["_seq_no"]
                    upd_kwargs["if_primary_term"] = existing["_primary_term"]
                try:
                    await client.update(**upd_kwargs)
                    updated += 1
                    break
                except Exception as exc:
                    if getattr(exc, "status_code", None) == 409:
                        continue
                    raise
        return updated

    async def close(self) -> None:
        clients_to_close = [*self._retired_clients]
        self._retired_clients.clear()
        if self._client is not None:
            clients_to_close.append(self._client)
            self._client = None
        for cli in clients_to_close:
            if hasattr(cli, "close"):
                try:
                    await cli.close()
                except Exception:
                    pass
