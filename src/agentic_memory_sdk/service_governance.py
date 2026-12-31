from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
from typing import Any


from .governance import (
    PlatformOntologyRegistrar,
)
from .models import (
    CompiledTBox,
    DomainPackSpec,
    ExtractionPayload,
    GraphFactReadResult,
    GraphVertexUpsert,
    MemoryRevisionRecord,
    OntologyAuditLogEntry,
    PlaybookRecord,
    RelationRule,
)
from ._service_mixin_host import _ServiceMixinHost
from .security import MemoryRole, get_current_principal

logger = logging.getLogger(__name__)


class OntologyAndGraphGovernanceMixin(_ServiceMixinHost):
    """Bottom-up ontology evolution, cold-start induction, answerability gate, and HITL graph/playbook governance."""

    async def evolve_app_ontology_from_overflow(
        self,
        app_name: str,
        *,
        min_confidence_to_promote: float = 0.75,
        min_support_count: int = 1,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> OntologyAuditLogEntry:
        """
        Bottom-Up Automated Schema Evolution:
          1. Scans quarantined overflow vertices (`p:CandidateConcept` with `[ProposedClass=...]`)
             and overflow edges (`RELATED_TO` with `[ProposedPredicate=...]`) in `app:{tenant}:{app}`.
          2. Canonicalizes candidate class names (`PascalCase` singular) and predicate names (`UPPER_SNAKE_CASE`)
             and aggregates support counts across occurrences (`min_support_count`).
          3. Evaluates candidate classes and predicates using `PlatformOntologyRegistrar` intelligence
             (anchoring classes to Layer 0 `UpperConceptType` and inferring functional/transitive flags
             from both lexical rules and empirical ABox graph cardinality).
          4. Modifies the app's live `CompiledTBox` in the registry (bumping `tbox.version`).
          5. Promotes the quarantined vertices and edges into `ctx.write_namespace` while keeping
             all original `source_episode_id`, `t_valid`, `t_created`, and `user_id` provenance intact!
          6. Appends an immutable `OntologyAuditLogEntry` with `source_episode_ids`.
        """
        from collections import defaultdict
        import re

        tenant_id, clean_app = self._split_tenant_app(app_name)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, "ontology_steward")
        tbox = ctx.tbox.model_copy(deep=True)
        prev_ver = tbox.version

        promoted_classes: dict[str, str] = {}
        promoted_relations: dict[str, dict[str, Any]] = {}
        modifications: list[str] = []
        source_ep_ids: set[str] = set()

        class_support: dict[str, int] = defaultdict(int)
        pred_support: dict[str, int] = defaultdict(int)
        pred_pairs: dict[str, list[tuple[str, str]]] = defaultdict(list)

        # 1. Inspect quarantined candidate vertices across any `SemanticStoreAdapter`
        if hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            matching_seeds: list[tuple[GraphVertexUpsert, str, str]] = []
            for (t_id, _vid), seed in seeds_dict.items():
                if t_id != tenant_id or seed.namespace != ctx.app_private_namespace:
                    continue
                m = re.search(r"\[ProposedClass=([^\]]+)\]\s*(.*)", seed.summary)
                if m:
                    cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                        m.group(1).strip()
                    )
                    clean_sum = m.group(2).strip()
                    class_support[cand_cls] += 1
                    matching_seeds.append((seed, cand_cls, clean_sum))

            # Also count class support from high-confidence overflow edges before promoting vertices
            if hasattr(self.graph, "edges"):
                for edge in getattr(self.graph, "edges"):
                    if (
                        edge.get("tenant_id") == tenant_id
                        and edge.get("namespace") == ctx.app_private_namespace
                        and float(edge.get("confidence", 0.0)) >= min_confidence_to_promote
                    ):
                        me = re.search(
                            r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]",
                            str(edge.get("fact_summary", "")),
                        )
                        if me:
                            p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(
                                me.group(1)
                            )
                            d_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                                me.group(2)
                            )
                            r_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                                me.group(3)
                            )
                            pred_support[p_norm] += 1
                            pred_pairs[p_norm].append(
                                (
                                    str(edge.get("source_vertex_id", "")),
                                    str(edge.get("target_vertex_id", "")),
                                )
                            )
                            for c_ref in (d_cls, r_cls):
                                if c_ref and c_ref != "owl:Thing":
                                    class_support[c_ref] += 1

            for seed, cand_cls, clean_sum in matching_seeds:
                if class_support[cand_cls] < min_support_count:
                    continue
                if cand_cls not in tbox.classes:
                    parent_upper = PlatformOntologyRegistrar.infer_upper_concept_parent(
                        cand_cls
                    )
                    tbox.classes[cand_cls] = parent_upper
                    promoted_classes[cand_cls] = parent_upper
                    modifications.append(
                        f"Promoted emergent class '{cand_cls}' -> '{parent_upper}' from quarantined overflow (support={class_support[cand_cls]})"
                    )
                seed.entity_class = cand_cls
                seed.upper_class = tbox.resolve_upper_class(cand_cls)
                seed.summary = clean_sum
                seed.namespace = ctx.write_namespace
        elif hasattr(self.semantic_store, "_get_pool"):
            pool = await getattr(self.semantic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    await conn.execute(
                        "SELECT set_config('app.app_name', $1, true)", ctx.app_name
                    )
                    await conn.execute(
                        "SELECT set_config('app.user_id', $1, true)", ctx.user_id
                    )
                    await conn.execute(
                        "SELECT set_config('app.read_namespaces', $1, true)",
                        ",".join(ctx.read_namespaces),
                    )
                    await conn.execute(
                        "SELECT set_config('app.write_namespace', $1, true)",
                        ctx.write_namespace,
                    )
                    rows = await conn.fetch(
                        """
                        SELECT neptune_vertex_id, canonical_name, summary_text
                        FROM graph_seed_index
                        WHERE tenant_id = $1 AND namespace = $2 AND summary_text LIKE '[ProposedClass=%'
                        """,
                        tenant_id,
                        ctx.app_private_namespace,
                    )
                    pg_matches: list[tuple[Any, str, str]] = []
                    for r in rows:
                        m = re.search(
                            r"\[ProposedClass=([^\]]+)\]\s*(.*)", r["summary_text"]
                        )
                        if m:
                            cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                                m.group(1).strip()
                            )
                            clean_sum = m.group(2).strip()
                            class_support[cand_cls] += 1
                            pg_matches.append((r, cand_cls, clean_sum))

                    for r, cand_cls, clean_sum in pg_matches:
                        if class_support[cand_cls] < min_support_count:
                            continue
                        if cand_cls not in tbox.classes:
                            parent_upper = PlatformOntologyRegistrar.infer_upper_concept_parent(
                                cand_cls
                            )
                            tbox.classes[cand_cls] = parent_upper
                            promoted_classes[cand_cls] = parent_upper
                            modifications.append(
                                f"Promoted emergent class '{cand_cls}' -> '{parent_upper}' from PostgreSQL quarantined overflow (support={class_support[cand_cls]})"
                            )
                        upper_c = tbox.resolve_upper_class(cand_cls)
                        c_name_val = str(r["canonical_name"] or "")
                        s_vec = await self.embedder.embed(f"{c_name_val}: {clean_sum}")
                        await conn.execute(
                            """
                            UPDATE graph_seed_index
                            SET entity_class = $3,
                                upper_class = $4,
                                summary_text = $5,
                                namespace = $6,
                                embedding = $7::vector,
                                updated_at = NOW()
                            WHERE tenant_id = $1 AND neptune_vertex_id = $2
                            """,
                            tenant_id,
                            r["neptune_vertex_id"],
                            cand_cls,
                            upper_c,
                            clean_sum,
                            ctx.write_namespace,
                            str(s_vec),
                        )
                        if hasattr(self.graph, "_run_cypher"):
                            await getattr(self.graph, "_run_cypher")(
                                tenant_id,
                                """
                                MATCH (n:Entity {`~id`: $vid, tenant_id: $tenant_id})
                                SET n.entity_class = $cls, n.upper_class = $ucls, n.summary = $sum, n.namespace = $ns
                                """,
                                {
                                    "vid": r["neptune_vertex_id"],
                                    "tenant_id": tenant_id,
                                    "cls": cand_cls,
                                    "ucls": upper_c,
                                    "sum": clean_sum,
                                    "ns": ctx.write_namespace,
                                },
                            )
                        elif hasattr(self.graph, "_get_pool"):
                            g_pool = await getattr(self.graph, "_get_pool")()
                            async with g_pool.acquire() as g_conn:
                                async with g_conn.transaction():
                                    await g_conn.execute(
                                        "SELECT set_config('app.tenant_id', $1, true)",
                                        tenant_id,
                                    )
                                    await g_conn.execute(
                                        """
                                        UPDATE platform_graph_vertices
                                        SET entity_class = $3,
                                            upper_class = $4,
                                            summary = $5,
                                            namespace = $6,
                                            updated_at = NOW()
                                        WHERE tenant_id = $1 AND vertex_id = $2
                                        """,
                                        tenant_id,
                                        r["neptune_vertex_id"],
                                        cand_cls,
                                        upper_c,
                                        clean_sum,
                                        ctx.write_namespace,
                                    )
                        elif hasattr(self.graph, "_get_redis") and hasattr(
                            self.graph, "_k_vertices"
                        ):
                            r_cli = await getattr(self.graph, "_get_redis")()
                            vkey = getattr(self.graph, "_k_vertices")(tenant_id)
                            vraw = await r_cli.hget(vkey, str(r["neptune_vertex_id"]))
                            if vraw:
                                v_obj = GraphVertexUpsert.model_validate_json(vraw)
                                v_obj.entity_class = cand_cls
                                v_obj.upper_class = upper_c
                                v_obj.summary = clean_sum
                                v_obj.namespace = ctx.write_namespace
                                await r_cli.hset(
                                    vkey, str(r["neptune_vertex_id"]), v_obj.model_dump_json()
                                )
        elif hasattr(self.semantic_store, "list_namespace_seeds") and hasattr(
            self.semantic_store, "upsert_semantic_seeds"
        ):
            ext_seeds = await self.semantic_store.list_namespace_seeds(
                ctx, ctx.app_private_namespace, limit=200
            )
            ext_matches: list[tuple[GraphVertexUpsert, str, str]] = []
            for s in ext_seeds:
                m = re.search(r"\[ProposedClass=([^\]]+)\]\s*(.*)", s.summary)
                if m:
                    cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(
                        m.group(1).strip()
                    )
                    clean_sum = m.group(2).strip()
                    class_support[cand_cls] += 1
                    ext_matches.append((s, cand_cls, clean_sum))
            promoted_seed_upserts: list[GraphVertexUpsert] = []
            for s, cand_cls, clean_sum in ext_matches:
                if class_support[cand_cls] < min_support_count:
                    continue
                if cand_cls not in tbox.classes:
                    parent_upper = PlatformOntologyRegistrar.infer_upper_concept_parent(
                        cand_cls
                    )
                    tbox.classes[cand_cls] = parent_upper
                    promoted_classes[cand_cls] = parent_upper
                    modifications.append(
                        f"Promoted emergent class '{cand_cls}' -> '{parent_upper}' from SemanticStoreAdapter overflow"
                    )
                upper_c = tbox.resolve_upper_class(cand_cls)
                s_vec = await self.embedder.embed(f"{s.canonical_name}: {clean_sum}")
                promoted_seed_upserts.append(
                    s.model_copy(
                        update={
                            "entity_class": cand_cls,
                            "upper_class": upper_c,
                            "summary": clean_sum,
                            "namespace": ctx.write_namespace,
                            "embedding": s_vec,
                        }
                    )
                )
            if promoted_seed_upserts:
                await self.semantic_store.upsert_semantic_seeds(ctx, promoted_seed_upserts)

        # 2. Inspect quarantined candidate edges (InMemory OR Neo4j Cypher)
        if hasattr(self.graph, "edges"):
            edges_list: list[dict[str, Any]] = getattr(self.graph, "edges")
            for edge in edges_list:
                if (
                    edge.get("tenant_id") != tenant_id
                    or edge.get("namespace") != ctx.app_private_namespace
                    or float(edge.get("confidence", 0.0)) < min_confidence_to_promote
                ):
                    continue
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    str(edge.get("fact_summary", "")),
                )
                if m:
                    raw_pred, dom_raw, rng_raw, clean_fact = (
                        m.group(1).strip(),
                        m.group(2).strip(),
                        m.group(3).strip(),
                        m.group(4).strip(),
                    )
                    norm_pred = PlatformOntologyRegistrar.canonicalize_predicate_name(
                        raw_pred
                    )
                    if pred_support[norm_pred] < min_support_count:
                        continue
                    dom_cls = PlatformOntologyRegistrar.canonicalize_class_name(dom_raw)
                    rng_cls = PlatformOntologyRegistrar.canonicalize_class_name(rng_raw)
                    for c_name in (dom_cls, rng_cls):
                        if c_name not in tbox.classes and c_name != "owl:Thing":
                            p_up = PlatformOntologyRegistrar.infer_upper_concept_parent(
                                c_name
                            )
                            tbox.classes[c_name] = p_up
                            promoted_classes[c_name] = p_up

                    if norm_pred not in tbox.relations:
                        is_func, is_trans = PlatformOntologyRegistrar.infer_relation_flags(
                            norm_pred, observed_pairs=pred_pairs[norm_pred]
                        )
                        rule = RelationRule(
                            predicate=norm_pred,
                            domain_class=dom_cls if dom_cls in tbox.classes else "owl:Thing",
                            range_class=rng_cls if rng_cls in tbox.classes else "owl:Thing",
                            is_functional=is_func,
                            is_transitive=is_trans,
                            description="Auto-promoted from emergent runtime overflow",
                        )
                        tbox.relations[norm_pred] = rule
                        promoted_relations[norm_pred] = rule.model_dump()
                        modifications.append(
                            f"Promoted emergent relation '{norm_pred}' ({dom_cls} -> {rng_cls}, functional={is_func}, support={pred_support[norm_pred]})"
                        )

                    # Promote edge in-place while keeping source_episode_id, t_valid, t_created intact!
                    edge["predicate"] = norm_pred
                    edge["fact_summary"] = clean_fact
                    edge["namespace"] = ctx.write_namespace
                    if edge.get("source_episode_id"):
                        source_ep_ids.add(str(edge["source_episode_id"]))
        elif hasattr(self.graph, "_run_cypher"):
            cypher_rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                """
                MATCH (s:Entity)-[r:RELATES {tenant_id: $tenant_id, namespace: $ns}]->(t:Entity)
                WHERE r.confidence >= $min_conf AND r.fact_summary STARTS WITH '[ProposedPredicate='
                RETURN r.edge_id AS edge_id, r.fact_summary AS fact_summary, r.source_episode_id AS ep_id,
                       coalesce(s.vertex_id, s.`~id`) AS src_id, coalesce(t.vertex_id, t.`~id`) AS tgt_id
                """,
                {
                    "tenant_id": tenant_id,
                    "ns": ctx.app_private_namespace,
                    "min_conf": min_confidence_to_promote,
                },
            )
            for r in cypher_rows:
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    str(r.get("fact_summary", "")),
                )
                if m:
                    p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(
                        m.group(1)
                    )
                    pred_support[p_norm] += 1
                    pred_pairs[p_norm].append(
                        (str(r.get("src_id", "")), str(r.get("tgt_id", "")))
                    )

            for r in cypher_rows:
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    str(r.get("fact_summary", "")),
                )
                if m:
                    raw_pred, dom_raw, rng_raw, clean_fact = (
                        m.group(1).strip(),
                        m.group(2).strip(),
                        m.group(3).strip(),
                        m.group(4).strip(),
                    )
                    norm_pred = PlatformOntologyRegistrar.canonicalize_predicate_name(
                        raw_pred
                    )
                    if pred_support[norm_pred] < min_support_count:
                        continue
                    dom_cls = PlatformOntologyRegistrar.canonicalize_class_name(dom_raw)
                    rng_cls = PlatformOntologyRegistrar.canonicalize_class_name(rng_raw)
                    for c_name in (dom_cls, rng_cls):
                        if c_name not in tbox.classes and c_name != "owl:Thing":
                            p_up = PlatformOntologyRegistrar.infer_upper_concept_parent(
                                c_name
                            )
                            tbox.classes[c_name] = p_up
                            promoted_classes[c_name] = p_up
                    if norm_pred not in tbox.relations:
                        is_func, is_trans = PlatformOntologyRegistrar.infer_relation_flags(
                            norm_pred, observed_pairs=pred_pairs[norm_pred]
                        )
                        rule = RelationRule(
                            predicate=norm_pred,
                            domain_class=dom_cls if dom_cls in tbox.classes else "owl:Thing",
                            range_class=rng_cls if rng_cls in tbox.classes else "owl:Thing",
                            is_functional=is_func,
                            is_transitive=is_trans,
                            description="Auto-promoted from Neo4j emergent runtime overflow",
                        )
                        tbox.relations[norm_pred] = rule
                        promoted_relations[norm_pred] = rule.model_dump()
                        modifications.append(
                            f"Promoted emergent relation '{norm_pred}' ({dom_cls} -> {rng_cls}, functional={is_func}, support={pred_support[norm_pred]})"
                        )
                    await getattr(self.graph, "_run_cypher")(
                        tenant_id,
                        """
                        MATCH ()-[r:RELATES {tenant_id: $tenant_id, edge_id: $edge_id}]->()
                        SET r.predicate = $pred, r.fact_summary = $sum, r.namespace = $ns
                        """,
                        {
                            "tenant_id": tenant_id,
                            "edge_id": r["edge_id"],
                            "pred": norm_pred,
                            "sum": clean_fact,
                            "ns": ctx.write_namespace,
                        },
                    )
                    if r.get("ep_id"):
                        source_ep_ids.add(str(r["ep_id"]))
        elif hasattr(self.graph, "_get_pool"):
            g_pool = await getattr(self.graph, "_get_pool")()
            async with g_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    pg_edge_rows = await conn.fetch(
                        """
                        SELECT edge_id, fact_summary, source_episode_id, source_vertex_id, target_vertex_id
                        FROM platform_graph_edges
                        WHERE tenant_id = $1
                          AND namespace = $2
                          AND confidence >= $3
                          AND fact_summary LIKE '[ProposedPredicate=%'
                        """,
                        tenant_id,
                        ctx.app_private_namespace,
                        float(min_confidence_to_promote),
                    )
                    for r in pg_edge_rows:
                        m = re.search(
                            r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                            str(r["fact_summary"] or ""),
                        )
                        if m:
                            p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(m.group(1))
                            pred_support[p_norm] += 1
                            pred_pairs[p_norm].append(
                                (str(r["source_vertex_id"]), str(r["target_vertex_id"]))
                            )
                    for r in pg_edge_rows:
                        m = re.search(
                            r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                            str(r["fact_summary"] or ""),
                        )
                        if not m:
                            continue
                        raw_pred, dom_raw, rng_raw, clean_fact = (
                            m.group(1).strip(),
                            m.group(2).strip(),
                            m.group(3).strip(),
                            m.group(4).strip(),
                        )
                        norm_pred = PlatformOntologyRegistrar.canonicalize_predicate_name(raw_pred)
                        if pred_support[norm_pred] < min_support_count:
                            continue
                        dom_cls = PlatformOntologyRegistrar.canonicalize_class_name(dom_raw)
                        rng_cls = PlatformOntologyRegistrar.canonicalize_class_name(rng_raw)
                        for c_name in (dom_cls, rng_cls):
                            if c_name not in tbox.classes and c_name != "owl:Thing":
                                p_up = PlatformOntologyRegistrar.infer_upper_concept_parent(c_name)
                                tbox.classes[c_name] = p_up
                                promoted_classes[c_name] = p_up
                        if norm_pred not in tbox.relations:
                            is_func, is_trans = PlatformOntologyRegistrar.infer_relation_flags(
                                norm_pred, observed_pairs=pred_pairs[norm_pred]
                            )
                            rule = RelationRule(
                                predicate=norm_pred,
                                domain_class=dom_cls if dom_cls in tbox.classes else "owl:Thing",
                                range_class=rng_cls if rng_cls in tbox.classes else "owl:Thing",
                                is_functional=is_func,
                                is_transitive=is_trans,
                                description="Auto-promoted from PostgreSQL emergent runtime overflow",
                            )
                            tbox.relations[norm_pred] = rule
                            promoted_relations[norm_pred] = rule.model_dump()
                            modifications.append(
                                f"Promoted emergent relation '{norm_pred}' ({dom_cls} -> {rng_cls}, functional={is_func}, support={pred_support[norm_pred]})"
                            )
                        await conn.execute(
                            """
                            UPDATE platform_graph_edges
                            SET predicate = $3, fact_summary = $4, namespace = $5
                            WHERE tenant_id = $1 AND edge_id = $2
                            """,
                            tenant_id,
                            r["edge_id"],
                            norm_pred,
                            clean_fact,
                            ctx.write_namespace,
                        )
                        if r["source_episode_id"]:
                            source_ep_ids.add(str(r["source_episode_id"]))
        elif hasattr(self.graph, "_get_redis") and hasattr(self.graph, "_k_edges"):
            from .models import GraphEdgeMutation

            r_cli = await getattr(self.graph, "_get_redis")()
            ekey = getattr(self.graph, "_k_edges")(tenant_id)
            raw_edges = await r_cli.hgetall(ekey)
            cand_redis_edges: list[tuple[str, GraphEdgeMutation]] = []
            for eid, eraw in raw_edges.items():
                e_obj = GraphEdgeMutation.model_validate_json(eraw)
                if (
                    e_obj.namespace == ctx.app_private_namespace
                    and float(e_obj.confidence) >= min_confidence_to_promote
                    and e_obj.fact_summary.startswith("[ProposedPredicate=")
                ):
                    cand_redis_edges.append((eid, e_obj))
                    m = re.search(
                        r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                        e_obj.fact_summary,
                    )
                    if m:
                        p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(m.group(1))
                        pred_support[p_norm] += 1
                        pred_pairs[p_norm].append((e_obj.source_vertex_id, e_obj.target_vertex_id))
            for eid, e_obj in cand_redis_edges:
                m = re.search(
                    r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                    e_obj.fact_summary,
                )
                if not m:
                    continue
                raw_pred, dom_raw, rng_raw, clean_fact = (
                    m.group(1).strip(),
                    m.group(2).strip(),
                    m.group(3).strip(),
                    m.group(4).strip(),
                )
                norm_pred = PlatformOntologyRegistrar.canonicalize_predicate_name(raw_pred)
                if pred_support[norm_pred] < min_support_count:
                    continue
                dom_cls = PlatformOntologyRegistrar.canonicalize_class_name(dom_raw)
                rng_cls = PlatformOntologyRegistrar.canonicalize_class_name(rng_raw)
                for c_name in (dom_cls, rng_cls):
                    if c_name not in tbox.classes and c_name != "owl:Thing":
                        p_up = PlatformOntologyRegistrar.infer_upper_concept_parent(c_name)
                        tbox.classes[c_name] = p_up
                        promoted_classes[c_name] = p_up
                if norm_pred not in tbox.relations:
                    is_func, is_trans = PlatformOntologyRegistrar.infer_relation_flags(
                        norm_pred, observed_pairs=pred_pairs[norm_pred]
                    )
                    rule = RelationRule(
                        predicate=norm_pred,
                        domain_class=dom_cls if dom_cls in tbox.classes else "owl:Thing",
                        range_class=rng_cls if rng_cls in tbox.classes else "owl:Thing",
                        is_functional=is_func,
                        is_transitive=is_trans,
                        description="Auto-promoted from Redis emergent runtime overflow",
                    )
                    tbox.relations[norm_pred] = rule
                    promoted_relations[norm_pred] = rule.model_dump()
                    modifications.append(
                        f"Promoted emergent relation '{norm_pred}' ({dom_cls} -> {rng_cls}, functional={is_func}, support={pred_support[norm_pred]})"
                    )
                e_obj.predicate = norm_pred
                e_obj.fact_summary = clean_fact
                e_obj.namespace = ctx.write_namespace
                await r_cli.hset(ekey, eid, e_obj.model_dump_json())
                if e_obj.source_episode_id:
                    source_ep_ids.add(e_obj.source_episode_id)

        if promoted_classes or promoted_relations:
            parts = (prev_ver.split(".") + ["0", "0"])[:3]
            try:
                parts[1] = str(int(parts[1]) + 1)
                tbox.version = ".".join(parts)
            except ValueError:
                tbox.version = f"{prev_ver}-evolved"

            # Persist updated TBox to Registry
            clean_read_ns = [
                ns for ns in ctx.read_namespaces if not ns.startswith("user:")
            ]
            await self.registry.register_app(
                tenant_id=tenant_id,
                app_name=clean_app,
                read_namespaces=clean_read_ns,
                write_namespace=ctx.write_namespace,
                tbox=tbox,
            )
            await self.semantic_cache.bump_mutation_watermark(
                tenant_id, app_name=clean_app, bump_tenant=True
            )

        audit_entry = OntologyAuditLogEntry(
            tenant_id=tenant_id,
            target_id=clean_app,
            action="AUTO_EVOLVE_FROM_OVERFLOW",
            previous_version=prev_ver,
            new_version=tbox.version,
            added_or_modified_classes=promoted_classes,
            added_or_modified_relations=promoted_relations,
            modifications_summary=modifications or ["No eligible overflow candidates met promotion threshold"],
            triggered_by="overflow_auto_evolution_steward",
            source_episode_ids=sorted(source_ep_ids),
        )
        if registrar is not None:
            await registrar.async_record_audit(audit_entry)
        return audit_entry

    async def induce_domain_pack(
        self,
        domain_name: str,
        *,
        transcripts: list[str] | None = None,
        app_name: str | None = None,
        version: str = "1.0.0",
        min_support_count: int = 1,
        min_confidence: float = 0.70,
        auto_register: bool = True,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> tuple[DomainPackSpec, OntologyAuditLogEntry, dict[str, Any]]:
        """
        Cold-Start Autonomous Ontology Induction:
        Synthesizes a complete Layer-1 `DomainPackSpec` (classes anchored under Layer 0 Upper Ontology,
        typed domain/range relations, and empirical + lexical `is_functional` / `is_transitive` rules)
        from either:
          1. A provided list of raw `transcripts` (conversations, incident logs, tickets, or docs), OR
          2. Stored episodic memories for `app_name` when `transcripts` is omitted.
        """
        ont_registrar = registrar or PlatformOntologyRegistrar(self.registry)
        corpus: list[str] = list(transcripts or [])
        principal = get_current_principal()
        tenant_id = (
            principal.tenant_id
            if (principal is not None and principal.tenant_id != "*")
            else "platform"
        )

        if not corpus and app_name:
            tenant_id, clean_app = self._split_tenant_app(app_name)
            if hasattr(self.seed_store, "episodes"):
                for ep in getattr(self.seed_store, "episodes"):
                    if ep.tenant_id == tenant_id and ep.app_name == clean_app:
                        corpus.append(ep.content_text)
            elif hasattr(self.seed_store, "_get_pool"):
                pool = await getattr(self.seed_store, "_get_pool")()
                async with pool.acquire() as conn:
                    async with conn.transaction():
                        await conn.execute(
                            "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                        )
                        await conn.execute(
                            "SELECT set_config('app.maintenance_sweep', 'true', true)"
                        )
                        rows = await conn.fetch(
                            """
                            SELECT content_text FROM episodic_memories
                            WHERE tenant_id = $1 AND app_name = $2
                            ORDER BY created_at DESC LIMIT 100
                            """,
                            tenant_id,
                            clean_app,
                        )
                    corpus.extend(r["content_text"] for r in rows)
            elif hasattr(self.episodic_store, "list_episodes_for_maintenance"):
                maint_eps = await getattr(
                    self.episodic_store, "list_episodes_for_maintenance"
                )(tenant_id)
                corpus.extend(
                    ep.content_text
                    for ep in maint_eps
                    if ep.tenant_id == tenant_id and ep.app_name == clean_app
                )

        discovery_tbox = CompiledTBox(allow_emergent_overflow=True)
        payloads: list[ExtractionPayload] = []
        for text in corpus:
            extracted = await self.extractor.extract(text, discovery_tbox)
            if not extracted.entities and not extracted.facts:
                extracted = PlatformOntologyRegistrar.heuristic_extract_from_transcript(
                    text
                )
            payloads.append(extracted)

        pack, audit, stats = ont_registrar.induce_domain_pack_from_payloads(
            domain_name=domain_name,
            payloads=payloads,
            version=version,
            min_support_count=min_support_count,
            min_confidence=min_confidence,
            tenant_id=tenant_id,
            auto_register=auto_register,
        )
        await ont_registrar.async_persist_pack_and_audit(
            pack,
            audit,
            tenant_id=tenant_id,
            persist_pack=auto_register,
        )
        return pack, audit, stats

    async def check_answerable(
        self,
        app_name: str,
        user_id: str,
        query: str,
        *,
        as_of_iso: str | None = None,
        max_hops: int = 2,
        registrar: PlatformOntologyRegistrar | None = None,
    ) -> dict[str, Any]:
        """
        Pre-flight Ontology & 3-Tier Memory Answerability / Coverage Check:
        Evaluates whether the app's governed `CompiledTBox` (classes, predicates, synonyms)
        and 3-Tier Memory (Bi-Temporal Graph ABox, Episodic Seed Store, and Procedural Playbooks)
        cover every domain concept and entity in `query` before the agent attempts an answer.
        """
        import re

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        tbox = ctx.tbox
        q_vec = await self.embedder.embed(query)

        seeds, episodes, matched_playbooks = await asyncio.gather(
            self.semantic_store.hybrid_seed_search(ctx, query, q_vec, limit=8),
            self.episodic_store.search_episodes(ctx, q_vec, limit=4),
            self.playbook_adapter.match_playbooks(
                ctx.tenant_id, ctx.read_namespaces, q_vec
            ),
        )
        graph_facts: list[GraphFactReadResult] = []
        graph_degraded = False
        if seeds and self.circuit_breaker.allow_request():
            try:
                graph_facts = await asyncio.wait_for(
                    self.graph.expand_active_subgraph(
                        ctx,
                        [s.vertex_id for s in seeds],
                        as_of_iso=as_of_iso,
                        max_hops=max_hops,
                        limit=25,
                    ),
                    timeout=self.graph_timeout_sec,
                )
                self.circuit_breaker.record_success()
            except (PermissionError, ValueError, TypeError):
                raise
            except Exception as exc:
                logger.warning(
                    "check_answerable graph expansion failed or timed out; degrading to seed/episodic coverage: %s",
                    exc,
                )
                self.circuit_breaker.record_failure()
                self.observability.inc("graph_degraded_fallback")
                graph_degraded = True
                graph_facts = []
        elif seeds:
            graph_degraded = True
            self.observability.inc("graph_degraded_fallback")

        # Build vocabulary from TBox classes, predicates, DomainPack synonyms, and recalled ABox/Episodic evidence
        upper_defaults = {
            "p:Actor",
            "p:Object",
            "p:Event",
            "p:Concept",
            "p:CandidateConcept",
            "p:UserPreference",
            "owl:Thing",
        }
        domain_classes = [c for c in tbox.classes if c not in upper_defaults]

        tbox_token_to_class: dict[str, str] = {}
        for cls_name in domain_classes:
            spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", cls_name).lower()
            tbox_token_to_class[spaced] = cls_name
            for w in spaced.split():
                if len(w) >= 3:
                    tbox_token_to_class[w] = cls_name
                    if w.endswith("s") and len(w) > 4:
                        tbox_token_to_class[w[:-1]] = cls_name
                    else:
                        tbox_token_to_class[w + "s"] = cls_name

        if registrar is not None:
            for pack in registrar._domain_packs.values():
                for cls_name, syns in pack.synonyms.items():
                    for syn in syns:
                        syn_low = syn.lower().strip()
                        tbox_token_to_class[syn_low] = cls_name
                        for w in re.split(r"[\s_\-]+", syn_low):
                            if len(w) >= 3:
                                tbox_token_to_class[w] = cls_name

        tbox_token_to_pred: dict[str, str] = {}
        for pred_name in tbox.relations:
            for w in pred_name.lower().split("_"):
                if len(w) >= 4 and w not in ("from", "with", "into", "over", "primary"):
                    tbox_token_to_pred[w] = pred_name

        evidence_blob_parts: list[str] = []
        matched_entities: list[str] = []
        for s in seeds:
            evidence_blob_parts.append(f"{s.canonical_name} {s.entity_class} {s.summary}")
            if s.canonical_name.lower() in query.lower() and s.canonical_name not in matched_entities:
                matched_entities.append(s.canonical_name)
        for gf in graph_facts:
            evidence_blob_parts.append(
                f"{gf.source_name} {gf.predicate} {gf.target_name} {gf.fact_summary}"
            )
            for ename in (gf.source_name, gf.target_name):
                if ename.lower() in query.lower() and ename not in matched_entities:
                    matched_entities.append(ename)
        for ep in episodes:
            evidence_blob_parts.append(ep.content_text)
        for pb in matched_playbooks:
            evidence_blob_parts.append(
                f"{pb.trigger_intent} {' '.join(pb.workflow_steps)} {pb.resolution_summary}"
            )
        evidence_text_low = " ".join(evidence_blob_parts).lower()

        # Extract candidate concepts & entities from the query
        q_low = query.lower()
        extracted_concepts: list[str] = []
        consumed_spans: list[tuple[int, int]] = []

        # 1. Explicit typed identifiers (ORD-88410, payment-router-01, us-east-1, SKU-9901, etc.)
        id_regex = re.compile(
            r"\b(?:[A-Z]{2,5}-[A-Za-z0-9\-]+|(?:us|eu|ap)-(?:east|west|central|south|north)-\d|[a-z0-9]+-(?:service|api|router|gateway|db|cluster|worker)(?:-\d+)?)\b"
        )
        for m in id_regex.finditer(query):
            val = m.group(0)
            if val not in extracted_concepts:
                extracted_concepts.append(val)
            consumed_spans.append((m.start(), m.end()))

        # 2. Multi-word business / technical domain phrases (e.g., 'return on ad spend', 'ad spend', 'loyalty tier')
        phrase_patterns = [
            "return on ad spend",
            "advertising spend",
            "ad spend",
            "marketing attribution",
            "customer acquisition cost",
            "churn prediction",
            "payroll tax",
            "carbon footprint",
            "loyalty tier",
            "fulfillment center",
            "delivery preference",
            "shipping carrier",
        ]
        for ph in phrase_patterns:
            idx = q_low.find(ph)
            if idx != -1:
                if not any(
                    not (idx + len(ph) <= s or idx >= e) for s, e in consumed_spans
                ):
                    extracted_concepts.append(ph)
                    consumed_spans.append((idx, idx + len(ph)))

        # 3. Remaining content words (excluding stopwords, calendar months, and pure numbers)
        stopwords = {
            "what",
            "was",
            "were",
            "for",
            "the",
            "and",
            "or",
            "in",
            "on",
            "at",
            "to",
            "from",
            "by",
            "with",
            "of",
            "is",
            "are",
            "be",
            "been",
            "how",
            "where",
            "when",
            "who",
            "which",
            "why",
            "did",
            "does",
            "do",
            "can",
            "could",
            "would",
            "should",
            "tell",
            "me",
            "about",
            "show",
            "find",
            "get",
            "give",
            "list",
            "check",
            "compute",
            "calculate",
            "current",
            "primary",
            "active",
            "status",
            "latest",
            "recent",
            "history",
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
            "today",
            "yesterday",
            "shipping",
            "shipped",
            "deployed",
            "running",
            "located",
            "assigned",
            "owned",
            "using",
            "used",
        }
        for m in re.finditer(r"\b[A-Za-z][A-Za-z0-9_]{2,}\b", query):
            if any(not (m.end() <= s or m.start() >= e) for s, e in consumed_spans):
                continue
            word = m.group(0)
            w_low = word.lower()
            if w_low in stopwords or w_low.isdigit():
                continue
            if w_low not in [c.lower() for c in extracted_concepts]:
                extracted_concepts.append(word)

        covered_concepts: list[str] = []
        unmatched_concepts: list[str] = []
        matched_tbox_classes: set[str] = set()
        matched_tbox_predicates: set[str] = set()

        for concept in extracted_concepts:
            c_low = concept.lower()
            in_tbox_cls = tbox_token_to_class.get(c_low)
            in_tbox_pred = tbox_token_to_pred.get(c_low)
            content_toks = [
                tok
                for tok in re.split(r"[\s_\-]+", c_low)
                if len(tok) >= 2 and tok not in stopwords
            ]
            if not in_tbox_cls and content_toks and all(
                tok in tbox_token_to_class for tok in content_toks
            ):
                in_tbox_cls = tbox_token_to_class[content_toks[-1]]
            if not in_tbox_pred and content_toks and all(
                tok in tbox_token_to_pred for tok in content_toks
            ):
                in_tbox_pred = tbox_token_to_pred[content_toks[-1]]

            in_evidence = c_low in evidence_text_low
            if in_tbox_cls:
                matched_tbox_classes.add(in_tbox_cls)
            if in_tbox_pred:
                matched_tbox_predicates.add(in_tbox_pred)

            if in_tbox_cls or in_tbox_pred or in_evidence:
                covered_concepts.append(concept)
            else:
                unmatched_concepts.append(concept)

        total_concepts = len(covered_concepts) + len(unmatched_concepts)
        has_any_evidence = bool(
            graph_facts or episodes or matched_playbooks or matched_entities
        )
        if total_concepts == 0:
            coverage_score = 1.0 if has_any_evidence else 0.0
        else:
            coverage_score = round(len(covered_concepts) / total_concepts, 2)

        if coverage_score >= 0.75 and not unmatched_concepts and has_any_evidence:
            status = "ANSWERABLE"
            answerable = True
            clarification_hint = (
                f"Query is fully covered by ontology and memory (coverage={coverage_score:.2f})."
            )
        elif coverage_score > 0.0 and (covered_concepts or has_any_evidence):
            status = "PARTIAL"
            answerable = False
            clarification_hint = (
                f"Partial coverage ({coverage_score:.2f}): ontology and memory cover {covered_concepts}, "
                f"but no ontology term or memory record covers {unmatched_concepts}. "
                "Ask the user to clarify or connect a Domain Pack for the missing concepts."
            )
        else:
            status = "UNANSWERABLE"
            answerable = False
            clarification_hint = (
                f"Unanswerable from current ontology and memory (coverage=0.00): "
                f"no ontology terms or stored memories match {unmatched_concepts or [query]}."
            )

        if graph_degraded:
            clarification_hint += (
                " (Note: knowledge-graph traversal degraded; coverage scored from seed and episodic evidence.)"
            )

        return {
            "query": query,
            "answerable": answerable,
            "status": status,
            "coverage_score": coverage_score,
            "covered_concepts": covered_concepts,
            "unmatched_concepts": unmatched_concepts,
            "matched_tbox_classes": sorted(matched_tbox_classes),
            "matched_tbox_predicates": sorted(matched_tbox_predicates),
            "matched_entities": matched_entities,
            "evidence_counts": {
                "graph_facts": len(graph_facts),
                "episodic_records": len(episodes),
                "playbooks": len(matched_playbooks),
            },
            "graph_degraded": graph_degraded,
            "clarification_hint": clarification_hint,
        }

    # ========================================================================
    # ENTERPRISE HUMAN-IN-THE-LOOP PLATFORM & GRAPH GOVERNANCE OPERATIONS
    # ========================================================================
    def get_platform_topology(
        self,
        registrar: PlatformOntologyRegistrar | None = None,
        *,
        auth_enabled: bool = False,
    ) -> dict[str, Any]:
        """Returns live adapter wiring per hexagonal storage port, worker status, and catalog summary."""
        packs = (
            sorted({p.pack_id for p in registrar._domain_packs.values()})
            if registrar is not None
            else []
        )
        return {
            "adapters": {
                "registry_adapter": type(self.registry).__name__,
                "episodic_adapter": type(self.episodic_store).__name__,
                "semantic_adapter": type(self.semantic_store).__name__,
                "seed_store_adapter": type(self.episodic_store).__name__,
                "graph_adapter": type(self.graph).__name__,
                "playbook_adapter": type(self.playbook_adapter).__name__,
                "session_adapter": type(self.session_store).__name__,
                "embedding_adapter": type(self.embedder).__name__,
                "extractor_adapter": type(self.extractor).__name__,
                "split_episodic_and_semantic": self.episodic_store is not self.semantic_store,
            },
            "workers": {
                "outbox_worker_running": bool(
                    (self._outbox_task is not None and not self._outbox_task.done())
                    or self.background_tasks.outbox_worker_running
                ),
                "maintenance_worker_running": self.maintenance_worker_running,
                "auto_dream_scheduler_running": self.background_tasks.dream_scheduler_running,
                "background_queue_workers_running": self.background_tasks.queue_workers_running,
                "pending_queue_depth": self.background_tasks.pending_queue_depth,
                "sync_outbox_immediately": self.sync_outbox_immediately,
            },
            "security": {
                "auth_enabled": auth_enabled,
                "postgres_rls_backed": self._pg_lifecycle_store() is not None,
            },
            "circuit_breaker_state": self.circuit_breaker.state,
            "default_extraction_mode": self.default_extraction_mode.value,
            "registered_domain_packs": packs,
        }

    async def check_readiness(
        self,
        timeout_sec: float = 2.5,
        *,
        include_error_details: bool = False,
    ) -> dict[str, Any]:
        """
        Deep Kubernetes/ECS readiness probe verifying live connectivity concurrently
        across every configured storage adapter (`registry`, `episodic`, `semantic`,
        `graph`, `playbook`, `session`) with bounded per-backend timeouts.
        """
        import inspect as _inspect
        import time as _time

        slots: list[tuple[str, Any]] = [
            ("registry", self.registry),
            ("episodic_store", self.episodic_store),
            ("semantic_store", self.semantic_store),
            ("graph", self.graph),
            ("playbook_adapter", self.playbook_adapter),
            ("session_store", self.session_store),
        ]

        def _is_redis_configured(obj: Any, _depth: int = 0) -> bool:
            if obj is None or _depth > 3:
                return False
            if getattr(obj, "redis_url", None) or getattr(obj, "_redis_url", None):
                return True
            if (
                getattr(obj, "_redis", None) is not None
                or getattr(obj, "_own_client", None) is not None
                or getattr(obj, "_redis_client", None) is not None
            ):
                return True
            src = getattr(obj, "_redis_source", None)
            if src is not None:
                if hasattr(src, "ping") and not hasattr(src, "_get_redis"):
                    return True
                return _is_redis_configured(src, _depth + 1)
            return False

        async def _probe_single(adapter: Any) -> str:
            if hasattr(adapter, "_get_pool"):
                pool = await getattr(adapter, "_get_pool")()
                async with pool.acquire() as conn:
                    val = await conn.fetchval("SELECT 1")
                if val is None or int(val) != 1:
                    raise RuntimeError(f"Unexpected SELECT 1 result: {val}")
                return "postgres_select_1_ok"
            if hasattr(adapter, "_run_cypher"):
                rows = await getattr(adapter, "_run_cypher")(
                    self.default_tenant_id, "RETURN 1 AS ok", {}
                )
                if not rows or int(rows[0].get("ok", 0)) != 1:
                    raise RuntimeError(f"Unexpected Cypher RETURN 1 result: {rows}")
                return (
                    "neptune_opencypher_ok"
                    if hasattr(adapter, "endpoints")
                    else "neo4j_bolt_ok"
                )
            if hasattr(adapter, "_get_client") and hasattr(adapter, "seed_index"):
                maybe_client = getattr(adapter, "_get_client")()
                os_client = (
                    await maybe_client
                    if _inspect.isawaitable(maybe_client)
                    else maybe_client
                )
                alive = await os_client.ping()
                if not alive:
                    raise RuntimeError("OpenSearch ping returned False")
                return "opensearch_ping_ok"
            if hasattr(adapter, "_get_redis"):
                if not _is_redis_configured(adapter):
                    return "in_memory_fallback_ok"
                r_client = await getattr(adapter, "_get_redis")()
                if r_client is None:
                    raise RuntimeError("Redis client unavailable despite redis configuration set")
                pong = await r_client.ping()
                if not pong:
                    raise RuntimeError("Redis PING returned falsy response")
                return "redis_ping_ok"
            return "in_memory_ok"

        unique_adapters: dict[int, Any] = {}
        for _slot_name, adapter in slots:
            unique_adapters.setdefault(id(adapter), adapter)

        async def _timed_probe(obj_id: int, adapter: Any) -> tuple[int, dict[str, Any]]:
            t0 = _time.perf_counter()
            try:
                detail = await asyncio.wait_for(_probe_single(adapter), timeout=timeout_sec)
                elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 2)
                return obj_id, {
                    "status": "ok",
                    "ready": True,
                    "adapter": type(adapter).__name__,
                    "latency_ms": elapsed_ms,
                    "detail": detail,
                }
            except Exception as exc:
                elapsed_ms = round((_time.perf_counter() - t0) * 1000.0, 2)
                logger.warning(
                    "Readiness probe failed for %s: %s",
                    type(adapter).__name__,
                    exc,
                )
                if include_error_details:
                    err_detail = f"{type(exc).__name__}: {exc}"
                elif isinstance(exc, asyncio.TimeoutError):
                    err_detail = "timeout"
                else:
                    err_detail = "backend_unavailable"
                return obj_id, {
                    "status": "error",
                    "ready": False,
                    "adapter": type(adapter).__name__,
                    "latency_ms": elapsed_ms,
                    "detail": err_detail,
                }

        probe_results = await asyncio.gather(
            *(_timed_probe(oid, adp) for oid, adp in unique_adapters.items())
        )
        probed_by_id = dict(probe_results)
        checks: dict[str, dict[str, Any]] = {}
        all_ready = True
        for slot_name, adapter in slots:
            entry = dict(probed_by_id[id(adapter)])
            if not entry["ready"]:
                all_ready = False
            checks[slot_name] = entry

        return {
            "status": "ready" if all_ready else "degraded",
            "ready": all_ready,
            "circuit_breaker_state": self.circuit_breaker.state,
            "checks": checks,
        }

    async def list_registered_apps(
        self, tenant_id: str | None = None
    ) -> list[dict[str, Any]]:
        """
        Lists onboarded agent applications (`AppMemoryManifest` / `CompiledTBox`) scoped strictly
        to the authenticated caller's tenant (unless global `PLATFORM_ADMIN` with `tenant_id='*'`).
        """
        principal = get_current_principal()
        effective_tenant = tenant_id
        allowed_apps: set[str] | None = None
        if principal is not None:
            is_global_admin = (
                principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
            )
            if not is_global_admin:
                if tenant_id and tenant_id != principal.tenant_id:
                    raise PermissionError(
                        f"Tenant isolation violation: principal '{principal.subject}' cannot list apps for tenant '{tenant_id}'"
                    )
                effective_tenant = principal.tenant_id
                if principal.allowed_apps is not None:
                    allowed_apps = {a.split(":", 1)[-1] for a in principal.allowed_apps}

        if hasattr(self.registry, "list_registered_apps"):
            raw_apps = await getattr(self.registry, "list_registered_apps")(
                effective_tenant
            )
            if allowed_apps is not None:
                return [
                    a for a in raw_apps if str(a.get("app_name", "")) in allowed_apps
                ]
            return list(raw_apps)

        apps_out: list[dict[str, Any]] = []
        if hasattr(self.registry, "registry") and isinstance(
            getattr(self.registry, "registry"), dict
        ):
            reg_map: dict[tuple[str, str], tuple[list[str], str, CompiledTBox]] = getattr(
                self.registry, "registry"
            )
            for (t_id, a_name), (read_ns, write_ns, tbox) in sorted(reg_map.items()):
                if effective_tenant and t_id != effective_tenant:
                    continue
                if allowed_apps is not None and a_name not in allowed_apps:
                    continue
                apps_out.append(
                    {
                        "tenant_id": t_id,
                        "app_name": a_name,
                        "read_namespaces": list(read_ns),
                        "write_namespace": write_ns,
                        "tbox_version": tbox.version,
                        "classes_count": len(tbox.classes),
                        "relations_count": len(tbox.relations),
                        "extraction_mode": tbox.extraction_mode.value,
                    }
                )
            return apps_out

        if hasattr(self.registry, "_get_pool"):
            import json as _json

            pool = await getattr(self.registry, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    rls_reg_t = effective_tenant if effective_tenant else "*"
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", rls_reg_t
                    )
                    if effective_tenant:
                        rows = await conn.fetch(
                            """
                            SELECT tenant_id, app_name, read_namespaces, write_namespace,
                                   ontology_schema, max_rpm, updated_at
                            FROM platform_app_registry
                            WHERE tenant_id = $1
                            ORDER BY tenant_id ASC, app_name ASC
                            """,
                            effective_tenant,
                        )
                    else:
                        rows = await conn.fetch(
                            """
                            SELECT tenant_id, app_name, read_namespaces, write_namespace,
                                   ontology_schema, max_rpm, updated_at
                            FROM platform_app_registry
                            ORDER BY tenant_id ASC, app_name ASC
                            """
                        )
            for r in rows:
                a_name = str(r["app_name"])
                if allowed_apps is not None and a_name not in allowed_apps:
                    continue
                raw_ont = r["ontology_schema"]
                if isinstance(raw_ont, str):
                    raw_ont = _json.loads(raw_ont)
                tbox_dict = raw_ont if isinstance(raw_ont, dict) else {}
                apps_out.append(
                    {
                        "tenant_id": str(r["tenant_id"]),
                        "app_name": a_name,
                        "read_namespaces": list(r["read_namespaces"] or []),
                        "write_namespace": str(r["write_namespace"]),
                        "tbox_version": str(tbox_dict.get("version", "1.0.0")),
                        "classes_count": len(tbox_dict.get("classes") or {}),
                        "relations_count": len(tbox_dict.get("relations") or {}),
                        "extraction_mode": str(tbox_dict.get("extraction_mode", "hot")),
                        "max_rpm": int(r["max_rpm"]),
                        "updated_at": r["updated_at"].isoformat() if r["updated_at"] else None,
                    }
                )
            return apps_out

        if hasattr(self.registry, "_get_redis"):
            import json as _json

            r_client = await getattr(self.registry, "_get_redis")()
            prefix = getattr(self.registry, "key_prefix", "adk_memory")
            pattern = (
                f"{prefix}:registry:{effective_tenant}:*"
                if effective_tenant
                else f"{prefix}:registry:*"
            )
            keys = [k async for k in r_client.scan_iter(match=pattern)]
            for k in sorted(keys):
                raw_val = await r_client.get(k)
                if not raw_val:
                    continue
                parsed = _json.loads(raw_val)
                parts = str(k).split(":")
                t_id = parts[-2] if len(parts) >= 2 else (effective_tenant or self.default_tenant_id)
                a_name = parts[-1]
                if allowed_apps is not None and a_name not in allowed_apps:
                    continue
                tbox_dict = parsed.get("tbox") or {}
                apps_out.append(
                    {
                        "tenant_id": t_id,
                        "app_name": a_name,
                        "read_namespaces": list(parsed.get("read_namespaces") or []),
                        "write_namespace": str(parsed.get("write_namespace", "")),
                        "tbox_version": str(tbox_dict.get("version", "1.0.0")),
                        "classes_count": len(tbox_dict.get("classes") or {}),
                        "relations_count": len(tbox_dict.get("relations") or {}),
                        "extraction_mode": str(tbox_dict.get("extraction_mode", "hot")),
                    }
                )
        return apps_out

    async def inspect_app_ontology_overflow(self, app_name: str) -> dict[str, Any]:
        """
        Human Steward Inspection Queue (`Bucket-2` Overflow):
        Returns all quarantined novel candidate classes (`[ProposedClass=...]`) and predicates
        (`[ProposedPredicate=...]`) in `app:{tenant}:{app}` before promoting via `evolve_app_ontology_from_overflow`.
        """
        from collections import defaultdict
        import re

        tenant_id, clean_app = self._split_tenant_app(app_name)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, "ontology_steward")

        class_counts: dict[str, int] = defaultdict(int)
        class_examples: dict[str, list[str]] = defaultdict(list)
        pred_counts: dict[str, int] = defaultdict(int)
        pred_meta: dict[str, dict[str, Any]] = {}

        # 1. Inspect quarantined seed vertices via `SemanticStoreAdapter`
        seed_rows: list[tuple[str, str]] = []
        if hasattr(self.semantic_store, "list_namespace_seeds"):
            ns_seeds = await self.semantic_store.list_namespace_seeds(
                ctx, ctx.app_private_namespace, limit=200
            )
            seed_rows = [(s.canonical_name, s.summary) for s in ns_seeds]
        elif hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            for (t_id, _vid), seed in seeds_dict.items():
                if t_id == tenant_id and seed.namespace == ctx.app_private_namespace:
                    seed_rows.append((seed.canonical_name, seed.summary))

        for cname, summary in seed_rows:
            m = re.search(r"\[ProposedClass=([^\]]+)\]\s*(.*)", summary)
            if m:
                cand_cls = PlatformOntologyRegistrar.canonicalize_class_name(m.group(1).strip())
                class_counts[cand_cls] += 1
                if cname and cname not in class_examples[cand_cls] and len(class_examples[cand_cls]) < 5:
                    class_examples[cand_cls].append(cname)

        # 2. Inspect quarantined overflow edges across InMemory, Neo4j/Neptune openCypher, or PostgresGraphAdapter
        edge_rows: list[tuple[str, float, str]] = []
        if hasattr(self.graph, "edges"):
            for edge in getattr(self.graph, "edges"):
                if (
                    edge.get("tenant_id") == tenant_id
                    and edge.get("namespace") == ctx.app_private_namespace
                    and edge.get("t_invalid") == "ACTIVE"
                ):
                    edge_rows.append(
                        (
                            str(edge.get("fact_summary", "")),
                            float(edge.get("confidence", 1.0)),
                            str(edge.get("source_episode_id", "")),
                        )
                    )
        elif hasattr(self.graph, "_run_cypher"):
            c_rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                """
                MATCH (s:Entity)-[r:RELATES {tenant_id: $tid, namespace: $ns, t_invalid: 'ACTIVE'}]->(t:Entity)
                WHERE r.fact_summary STARTS WITH '[ProposedPredicate='
                RETURN r.fact_summary AS summary,
                       coalesce(r.confidence, 1.0) AS conf,
                       coalesce(r.source_episode_id, '') AS ep_id
                LIMIT 200
                """,
                {"tid": tenant_id, "ns": ctx.app_private_namespace},
            )
            edge_rows = [
                (str(r["summary"]), float(r.get("conf", 1.0)), str(r.get("ep_id", "")))
                for r in c_rows
            ]
        elif hasattr(self.graph, "_get_pool"):
            pool = await getattr(self.graph, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    p_rows = await conn.fetch(
                        """
                        SELECT fact_summary, confidence, source_episode_id
                        FROM platform_graph_edges
                        WHERE tenant_id = $1 AND namespace = $2 AND t_invalid = 'ACTIVE'
                          AND fact_summary LIKE '[ProposedPredicate=%'
                        LIMIT 200
                        """,
                        tenant_id,
                        ctx.app_private_namespace,
                    )
            edge_rows = [
                (str(r["fact_summary"]), float(r["confidence"]), str(r["source_episode_id"]))
                for r in p_rows
            ]
        elif hasattr(self.graph, "_get_redis") and hasattr(self.graph, "_k_edges"):
            from .models import GraphEdgeMutation

            r_cli = await getattr(self.graph, "_get_redis")()
            raw_edges = await r_cli.hvals(getattr(self.graph, "_k_edges")(tenant_id))
            for raw_e in raw_edges:
                e_obj = GraphEdgeMutation.model_validate_json(raw_e)
                if (
                    e_obj.namespace == ctx.app_private_namespace
                    and e_obj.t_invalid == "ACTIVE"
                    and e_obj.fact_summary.startswith("[ProposedPredicate=")
                ):
                    edge_rows.append(
                        (e_obj.fact_summary, float(e_obj.confidence), e_obj.source_episode_id)
                    )

        for f_sum, conf, ep_id in edge_rows:
            me = re.search(
                r"\[ProposedPredicate=([^\]|]+)\|([^\->]+)->([^\]]+)\]\s*(.*)",
                f_sum,
            )
            if me:
                p_norm = PlatformOntologyRegistrar.canonicalize_predicate_name(me.group(1))
                d_cls = PlatformOntologyRegistrar.canonicalize_class_name(me.group(2))
                r_cls = PlatformOntologyRegistrar.canonicalize_class_name(me.group(3))
                clean_fact = me.group(4).strip()
                pred_counts[p_norm] += 1
                entry = pred_meta.setdefault(
                    p_norm,
                    {
                        "proposed_predicate": p_norm,
                        "proposed_domain": d_cls,
                        "proposed_range": r_cls,
                        "max_confidence": conf,
                        "sample_facts": [],
                        "source_episode_ids": [],
                    },
                )
                entry["max_confidence"] = max(float(entry["max_confidence"]), conf)
                if clean_fact and clean_fact not in entry["sample_facts"] and len(entry["sample_facts"]) < 5:
                    entry["sample_facts"].append(clean_fact)
                if ep_id and ep_id not in entry["source_episode_ids"]:
                    entry["source_episode_ids"].append(ep_id)

        candidate_classes = [
            {
                "proposed_class": cls_name,
                "inferred_upper_class": PlatformOntologyRegistrar.infer_upper_concept_parent(cls_name),
                "already_in_tbox": cls_name in ctx.tbox.classes,
                "support_count": count,
                "sample_entities": class_examples[cls_name],
            }
            for cls_name, count in sorted(class_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        candidate_relations = [
            {
                **pred_meta[p_name],
                "already_in_tbox": p_name in ctx.tbox.relations,
                "support_count": count,
            }
            for p_name, count in sorted(pred_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        return {
            "tenant_id": tenant_id,
            "app_name": clean_app,
            "quarantine_namespace": ctx.app_private_namespace,
            "target_governed_namespace": ctx.write_namespace,
            "candidate_classes_count": len(candidate_classes),
            "candidate_relations_count": len(candidate_relations),
            "candidate_classes": candidate_classes,
            "candidate_relations": candidate_relations,
        }

    async def query_graph_facts(
        self,
        app_name: str,
        user_id: str = "inspector",
        *,
        query: str = "",
        as_of_iso: str | None = None,
        max_hops: int = 2,
        limit: int = 50,
        include_historical: bool = False,
    ) -> list[GraphFactReadResult]:
        """
        Queries structured Tier-2 Bi-Temporal Knowledge Graph facts (`GraphFactReadResult`)
        for human stewards, debugging, and audit UIs (supports semantic `query`, unfiltered
        namespace listing, `as_of_iso` time-travel, or `include_historical=True`).
        """
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)

        if query.strip() and not include_historical:
            q_vec = await self.embedder.embed(query)
            seeds = await self.semantic_store.hybrid_seed_search(ctx, query, q_vec, limit=8)
            seed_ids = [s.vertex_id for s in seeds]
            if seed_ids:
                return await self.graph.expand_active_subgraph(
                    ctx,
                    seed_ids,
                    as_of_iso=as_of_iso,
                    max_hops=max_hops,
                    limit=limit,
                )

        # Direct namespace-scoped graph inspection (active, point-in-time `as_of_iso`, or full bi-temporal history)
        out: list[GraphFactReadResult] = []
        q_low = query.strip().lower()
        if hasattr(self.graph, "edges") and hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            for r in getattr(self.graph, "edges"):
                if r.get("tenant_id") != tenant_id or r.get("namespace") not in ctx.read_namespaces:
                    continue
                t_val = str(r.get("t_valid", ""))
                t_inv = str(r.get("t_invalid", "ACTIVE"))
                if not include_historical:
                    if as_of_iso is None:
                        if t_inv != "ACTIVE":
                            continue
                    elif not (t_val <= as_of_iso and (t_inv == "ACTIVE" or t_inv > as_of_iso)):
                        continue
                s_seed = seeds_dict.get((tenant_id, str(r.get("source_vertex_id", ""))))
                t_seed = seeds_dict.get((tenant_id, str(r.get("target_vertex_id", ""))))
                s_name = s_seed.canonical_name if s_seed else str(r.get("source_vertex_id", ""))
                t_name = t_seed.canonical_name if t_seed else str(r.get("target_vertex_id", ""))
                f_sum = str(r.get("fact_summary", ""))
                pred = str(r.get("predicate", ""))
                if q_low and not any(
                    q_low in fld.lower() for fld in (s_name, t_name, pred, f_sum)
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=s_name,
                        source_class=s_seed.entity_class if s_seed else "p:Concept",
                        predicate=pred,
                        target_name=t_name,
                        target_class=t_seed.entity_class if t_seed else "p:Concept",
                        fact_summary=f_sum,
                        t_valid=t_val,
                        t_invalid=t_inv,
                        namespace=str(r.get("namespace", "")),
                        source_episode_id=str(r.get("source_episode_id", "")),
                        confidence=float(r.get("confidence", 1.0)),
                    )
                )
                if len(out) >= limit:
                    break
            return out

        if hasattr(self.graph, "_run_cypher"):
            if include_historical:
                temp_clause = "true"
            elif as_of_iso is None:
                temp_clause = "r.t_invalid = 'ACTIVE'"
            else:
                temp_clause = "r.t_valid <= $as_of AND (r.t_invalid = 'ACTIVE' OR r.t_invalid > $as_of)"
            rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                f"""
                MATCH (s:Entity)-[r:RELATES]->(t:Entity)
                WHERE s.tenant_id = $tid
                  AND t.tenant_id = $tid
                  AND r.namespace IN $read_ns
                  AND {temp_clause}
                RETURN s.canonical_name AS src,
                       coalesce(s.entity_class, 'p:Concept') AS src_cls,
                       r.predicate AS pred,
                       t.canonical_name AS tgt,
                       coalesce(t.entity_class, 'p:Concept') AS tgt_cls,
                       r.fact_summary AS summary,
                       r.t_valid AS t_valid,
                       r.t_invalid AS t_invalid,
                       r.namespace AS ns,
                       coalesce(r.source_episode_id, '') AS ep_id,
                       coalesce(r.confidence, 1.0) AS conf
                ORDER BY r.t_valid DESC
                LIMIT $limit
                """,
                {
                    "tid": tenant_id,
                    "read_ns": ctx.read_namespaces,
                    "as_of": as_of_iso or "",
                    "limit": limit * 2 if q_low else limit,
                },
            )
            for r in rows:
                if q_low and not any(
                    q_low in str(r.get(k, "")).lower()
                    for k in ("src", "tgt", "pred", "summary")
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=str(r["src"]),
                        source_class=str(r.get("src_cls", "p:Concept")),
                        predicate=str(r["pred"]),
                        target_name=str(r["tgt"]),
                        target_class=str(r.get("tgt_cls", "p:Concept")),
                        fact_summary=str(r["summary"]),
                        t_valid=str(r["t_valid"]),
                        t_invalid=str(r["t_invalid"]),
                        namespace=str(r["ns"]),
                        source_episode_id=str(r.get("ep_id", "")),
                        confidence=float(r.get("conf", 1.0)),
                    )
                )
                if len(out) >= limit:
                    break
            return out

        if hasattr(self.graph, "_get_pool"):
            pool = await getattr(self.graph, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    rows = await conn.fetch(
                        """
                        SELECT sv.canonical_name AS src, sv.entity_class AS src_cls,
                               e.predicate AS pred, tv.canonical_name AS tgt, tv.entity_class AS tgt_cls,
                               e.fact_summary AS summary, e.t_valid, e.t_invalid, e.namespace AS ns,
                               e.source_episode_id AS ep_id, e.confidence AS conf
                        FROM platform_graph_edges e
                        JOIN platform_graph_vertices sv
                          ON sv.tenant_id = e.tenant_id AND sv.vertex_id = e.source_vertex_id
                        JOIN platform_graph_vertices tv
                          ON tv.tenant_id = e.tenant_id AND tv.vertex_id = e.target_vertex_id
                        WHERE e.tenant_id = $1 AND e.namespace = ANY($2::text[])
                        ORDER BY e.t_valid DESC
                        LIMIT $3
                        """,
                        tenant_id,
                        ctx.read_namespaces,
                        limit * 3,
                    )
            for r in rows:
                t_val = str(r["t_valid"])
                t_inv = str(r["t_invalid"])
                if not include_historical:
                    if as_of_iso is None and t_inv != "ACTIVE":
                        continue
                    if as_of_iso is not None and not (
                        t_val <= as_of_iso and (t_inv == "ACTIVE" or t_inv > as_of_iso)
                    ):
                        continue
                if q_low and not any(
                    q_low in str(r[k]).lower() for k in ("src", "tgt", "pred", "summary")
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=str(r["src"]),
                        source_class=str(r["src_cls"]),
                        predicate=str(r["pred"]),
                        target_name=str(r["tgt"]),
                        target_class=str(r["tgt_cls"]),
                        fact_summary=str(r["summary"]),
                        t_valid=t_val,
                        t_invalid=t_inv,
                        namespace=str(r["ns"]),
                        source_episode_id=str(r["ep_id"] or ""),
                        confidence=float(r["conf"]),
                    )
                )
                if len(out) >= limit:
                    break
            return out

        if hasattr(self.graph, "_get_redis") and hasattr(self.graph, "_k_edges"):
            from .models import GraphEdgeMutation

            r_cli = await getattr(self.graph, "_get_redis")()
            raw_verts = await r_cli.hgetall(getattr(self.graph, "_k_vertices")(tenant_id))
            verts_by_id = {
                vid: GraphVertexUpsert.model_validate_json(vraw)
                for vid, vraw in raw_verts.items()
            }
            raw_edges = await r_cli.hvals(getattr(self.graph, "_k_edges")(tenant_id))
            parsed_edges = [GraphEdgeMutation.model_validate_json(er) for er in raw_edges]
            parsed_edges.sort(key=lambda x: x.t_valid, reverse=True)
            for e_obj in parsed_edges:
                if e_obj.namespace not in ctx.read_namespaces:
                    continue
                if not include_historical:
                    if as_of_iso is None and e_obj.t_invalid != "ACTIVE":
                        continue
                    if as_of_iso is not None and not (
                        e_obj.t_valid <= as_of_iso
                        and (e_obj.t_invalid == "ACTIVE" or e_obj.t_invalid > as_of_iso)
                    ):
                        continue
                sv = verts_by_id.get(e_obj.source_vertex_id)
                tv = verts_by_id.get(e_obj.target_vertex_id)
                s_name = sv.canonical_name if sv else e_obj.source_vertex_id
                t_name = tv.canonical_name if tv else e_obj.target_vertex_id
                if q_low and not any(
                    q_low in fld.lower()
                    for fld in (s_name, t_name, e_obj.predicate, e_obj.fact_summary)
                ):
                    continue
                out.append(
                    GraphFactReadResult(
                        source_name=s_name,
                        source_class=sv.entity_class if sv else "p:Concept",
                        predicate=e_obj.predicate,
                        target_name=t_name,
                        target_class=tv.entity_class if tv else "p:Concept",
                        fact_summary=e_obj.fact_summary,
                        t_valid=e_obj.t_valid,
                        t_invalid=e_obj.t_invalid,
                        namespace=e_obj.namespace,
                        source_episode_id=e_obj.source_episode_id,
                        confidence=float(e_obj.confidence),
                    )
                )
                if len(out) >= limit:
                    break
        return out

    async def invalidate_graph_fact(
        self,
        *,
        app_name: str,
        source_name: str,
        predicate: str,
        target_name: str,
        user_id: str = "steward",
        invalidated_at_iso: str | None = None,
        actor: str = "ontology_steward",
        reason: str = "Manual human steward invalidation",
    ) -> dict[str, Any]:
        """
        Human-in-the-Loop Graph Correction:
        Closes `t_invalid` on matching active `(source_name, predicate, target_name)` edge(s)
        within the app's readable namespaces across InMemory, Neo4j, Amazon Neptune, or PostgreSQL,
        and logs an immutable `MemoryRevisionRecord(action='GRAPH_FACT_INVALIDATE')`.
        """
        principal = get_current_principal()
        if principal is not None and not (
            principal.has_role(MemoryRole.ONTOLOGY_STEWARD)
            or principal.has_role(MemoryRole.COMPLIANCE_ADMIN)
        ):
            raise PermissionError(
                f"Forbidden: manual graph fact invalidation requires ONTOLOGY_STEWARD or COMPLIANCE_ADMIN (caller '{principal.subject}')"
            )

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        inv_ts = invalidated_at_iso or datetime.now(timezone.utc).isoformat()
        s_norm = source_name.strip().lower()
        p_norm = predicate.strip().upper()
        t_norm = target_name.strip().lower()
        invalidated_count = 0

        if hasattr(self.graph, "edges") and hasattr(self.semantic_store, "seeds"):
            seeds_dict: dict[tuple[str, str], GraphVertexUpsert] = getattr(
                self.semantic_store, "seeds"
            )
            for edge in getattr(self.graph, "edges"):
                if (
                    edge.get("tenant_id") != tenant_id
                    or edge.get("namespace") not in ctx.read_namespaces
                    or edge.get("t_invalid") != "ACTIVE"
                    or str(edge.get("predicate", "")).upper() != p_norm
                ):
                    continue
                s_seed = seeds_dict.get((tenant_id, str(edge.get("source_vertex_id", ""))))
                t_seed = seeds_dict.get((tenant_id, str(edge.get("target_vertex_id", ""))))
                if (
                    s_seed
                    and t_seed
                    and s_seed.canonical_name.strip().lower() == s_norm
                    and t_seed.canonical_name.strip().lower() == t_norm
                ):
                    edge["t_invalid"] = inv_ts
                    invalidated_count += 1
        elif hasattr(self.graph, "_run_cypher"):
            rows = await getattr(self.graph, "_run_cypher")(
                tenant_id,
                """
                MATCH (s:Entity {tenant_id: $tid})-[r:RELATES {t_invalid: 'ACTIVE'}]->(t:Entity {tenant_id: $tid})
                WHERE r.namespace IN $read_ns
                  AND toLower(s.canonical_name) = $src
                  AND toUpper(r.predicate) = $pred
                  AND toLower(t.canonical_name) = $tgt
                SET r.t_invalid = $inv_ts
                RETURN count(r) AS cnt
                """,
                {
                    "tid": tenant_id,
                    "read_ns": ctx.read_namespaces,
                    "src": s_norm,
                    "pred": p_norm,
                    "tgt": t_norm,
                    "inv_ts": inv_ts,
                },
            )
            if rows:
                invalidated_count = int(rows[0].get("cnt", 0))
        elif hasattr(self.graph, "_get_pool"):
            pool = await getattr(self.graph, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    rows = await conn.fetch(
                        """
                        UPDATE platform_graph_edges e
                        SET t_invalid = $6
                        FROM platform_graph_vertices sv, platform_graph_vertices tv
                        WHERE e.tenant_id = $1
                          AND sv.tenant_id = $1 AND sv.vertex_id = e.source_vertex_id
                          AND tv.tenant_id = $1 AND tv.vertex_id = e.target_vertex_id
                          AND e.namespace = ANY($2::text[])
                          AND e.t_invalid = 'ACTIVE'
                          AND LOWER(sv.canonical_name) = $3
                          AND UPPER(e.predicate) = $4
                          AND LOWER(tv.canonical_name) = $5
                        RETURNING e.edge_id
                        """,
                        tenant_id,
                        ctx.read_namespaces,
                        s_norm,
                        p_norm,
                        t_norm,
                        inv_ts,
                    )
                    invalidated_count = len(rows)
        elif hasattr(self.graph, "_get_redis") and hasattr(self.graph, "_k_edges"):
            from .models import GraphEdgeMutation

            r_cli = await getattr(self.graph, "_get_redis")()
            raw_verts = await r_cli.hgetall(getattr(self.graph, "_k_vertices")(tenant_id))
            verts_by_id = {
                vid: GraphVertexUpsert.model_validate_json(vraw)
                for vid, vraw in raw_verts.items()
            }
            ekey = getattr(self.graph, "_k_edges")(tenant_id)
            raw_edges = await r_cli.hgetall(ekey)
            for eid, eraw in raw_edges.items():
                e_obj = GraphEdgeMutation.model_validate_json(eraw)
                if e_obj.namespace not in ctx.read_namespaces or e_obj.t_invalid != "ACTIVE":
                    continue
                if e_obj.predicate.strip().upper() != p_norm:
                    continue
                sv = verts_by_id.get(e_obj.source_vertex_id)
                tv = verts_by_id.get(e_obj.target_vertex_id)
                if (
                    sv
                    and tv
                    and sv.canonical_name.strip().lower() == s_norm
                    and tv.canonical_name.strip().lower() == t_norm
                ):
                    e_obj.t_invalid = inv_ts
                    await r_cli.hset(ekey, eid, e_obj.model_dump_json())
                    invalidated_count += 1

        if invalidated_count == 0:
            raise ValueError(
                f"No active graph fact matching ({source_name})-[:{p_norm}]->({target_name}) found in tenant '{tenant_id}'."
            )

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=f"graph:{source_name.strip()}:{p_norm}:{target_name.strip()}",
            action="GRAPH_FACT_INVALIDATE",
            previous_content=f"({source_name.strip()})-[:{p_norm} {{t_invalid='ACTIVE'}}]->({target_name.strip()})",
            new_content=f"t_invalid={inv_ts}",
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        await self.semantic_cache.bump_mutation_watermark(
            tenant_id, entity_names=[source_name, target_name]
        )
        return {
            "status": "invalidated",
            "invalidated_count": invalidated_count,
            "invalidated_at_iso": inv_ts,
            "revision": rev.model_dump(),
        }

    async def list_playbooks(
        self, app_name: str, user_id: str = "inspector"
    ) -> list[PlaybookRecord]:
        """Lists active Tier-3 Procedural Playbooks visible to `app_name` across InMemory, Redis, or Postgres."""
        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)

        if hasattr(self.playbook_adapter, "playbooks") and isinstance(
            getattr(self.playbook_adapter, "playbooks"), dict
        ):
            pb_map: dict[tuple[str, str], PlaybookRecord] = getattr(
                self.playbook_adapter, "playbooks"
            )
            return [
                pb
                for (t_id, _pid), pb in pb_map.items()
                if t_id == tenant_id and pb.namespace in ctx.read_namespaces
            ]

        if hasattr(self.playbook_adapter, "_get_redis"):
            r_client = await getattr(self.playbook_adapter, "_get_redis")()
            if r_client is not None:
                rkey = f"{getattr(self.playbook_adapter, 'key_prefix')}:{tenant_id}"
                raw_map = await r_client.hgetall(rkey)
                out_pbs: list[PlaybookRecord] = []
                for raw_json in raw_map.values():
                    pb = PlaybookRecord.model_validate_json(raw_json)
                    if pb.namespace in ctx.read_namespaces:
                        out_pbs.append(pb)
                return sorted(out_pbs, key=lambda p: (-p.success_count, p.playbook_id))
            local_pbs: dict[tuple[str, str], PlaybookRecord] = getattr(
                self.playbook_adapter, "_local_playbooks", {}
            )
            return [
                pb
                for (t_id, _pid), pb in local_pbs.items()
                if t_id == tenant_id and pb.namespace in ctx.read_namespaces
            ]

        if hasattr(self.playbook_adapter, "_get_pool"):
            import json as _json

            pool = await getattr(self.playbook_adapter, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    rows = await conn.fetch(
                        """
                        SELECT playbook_id, namespace, app_name, trigger_intent,
                               workflow_steps, resolution_summary, success_count
                        FROM platform_playbooks
                        WHERE tenant_id = $1 AND namespace = ANY($2::text[])
                        ORDER BY success_count DESC, updated_at DESC
                        """,
                        tenant_id,
                        ctx.read_namespaces,
                    )
            return [
                PlaybookRecord(
                    playbook_id=str(r["playbook_id"]),
                    tenant_id=tenant_id,
                    namespace=str(r["namespace"]),
                    app_name=str(r["app_name"]),
                    trigger_intent=str(r["trigger_intent"]),
                    workflow_steps=_json.loads(r["workflow_steps"])
                    if isinstance(r["workflow_steps"], str)
                    else list(r["workflow_steps"]),
                    resolution_summary=str(r["resolution_summary"]),
                    success_count=int(r["success_count"]),
                )
                for r in rows
            ]
        return []

    async def delete_playbook(
        self,
        app_name: str,
        playbook_id: str,
        *,
        user_id: str = "steward",
        actor: str = "ontology_steward",
        reason: str = "Manual playbook retirement",
    ) -> dict[str, Any]:
        """Retires/deletes a Tier-3 Procedural Playbook after verifying tenant & namespace visibility."""
        principal = get_current_principal()
        if principal is not None and not (
            principal.has_role(MemoryRole.ONTOLOGY_STEWARD)
            or principal.has_role(MemoryRole.COMPLIANCE_ADMIN)
        ):
            raise PermissionError(
                f"Forbidden: playbook deletion requires ONTOLOGY_STEWARD or COMPLIANCE_ADMIN (caller '{principal.subject}')"
            )

        tenant_id, clean_app = self._split_tenant_app(app_name, user_id=user_id)
        ctx = await self.registry.resolve_context(tenant_id, clean_app, user_id)
        prev_intent: str | None = None

        if hasattr(self.playbook_adapter, "playbooks") and isinstance(
            getattr(self.playbook_adapter, "playbooks"), dict
        ):
            pb_map: dict[tuple[str, str], PlaybookRecord] = getattr(
                self.playbook_adapter, "playbooks"
            )
            target = pb_map.get((tenant_id, playbook_id))
            if target and target.namespace in ctx.read_namespaces:
                prev_intent = target.trigger_intent
                del pb_map[(tenant_id, playbook_id)]
        elif hasattr(self.playbook_adapter, "_get_redis"):
            r_client = await getattr(self.playbook_adapter, "_get_redis")()
            if r_client is not None:
                rkey = f"{getattr(self.playbook_adapter, 'key_prefix')}:{tenant_id}"
                raw_json = await r_client.hget(rkey, playbook_id)
                if raw_json:
                    cand = PlaybookRecord.model_validate_json(raw_json)
                    if cand.namespace in ctx.read_namespaces:
                        prev_intent = cand.trigger_intent
                        await r_client.hdel(rkey, playbook_id)
            else:
                local_pbs: dict[tuple[str, str], PlaybookRecord] = getattr(
                    self.playbook_adapter, "_local_playbooks", {}
                )
                target = local_pbs.get((tenant_id, playbook_id))
                if target and target.namespace in ctx.read_namespaces:
                    prev_intent = target.trigger_intent
                    del local_pbs[(tenant_id, playbook_id)]
        elif hasattr(self.playbook_adapter, "_get_pool"):
            pool = await getattr(self.playbook_adapter, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        "SELECT set_config('app.tenant_id', $1, true)", tenant_id
                    )
                    row = await conn.fetchrow(
                        """
                        DELETE FROM platform_playbooks
                        WHERE tenant_id = $1 AND playbook_id = $2 AND namespace = ANY($3::text[])
                        RETURNING trigger_intent
                        """,
                        tenant_id,
                        playbook_id,
                        ctx.read_namespaces,
                    )
                    if row:
                        prev_intent = str(row["trigger_intent"])

        if prev_intent is None:
            raise ValueError(
                f"Playbook '{playbook_id}' not found in tenant '{tenant_id}' for app '{clean_app}'."
            )

        rev = MemoryRevisionRecord(
            tenant_id=tenant_id,
            app_name=clean_app,
            user_id=user_id,
            memory_id=f"playbook:{playbook_id}",
            action="PLAYBOOK_DELETE",
            previous_content=prev_intent,
            reason=reason,
            actor=actor,
        )
        await self._persist_revision(rev)
        await self.semantic_cache.bump_mutation_watermark(
            tenant_id, app_name=clean_app, bump_tenant=True
        )
        return {"status": "deleted", "playbook_id": playbook_id, "revision": rev.model_dump()}

    async def get_outbox_status(self, batch_size: int = 50) -> dict[str, Any]:
        """Inspects transactional outbox counts and pending graph relay items (requires global PLATFORM_ADMIN)."""
        principal = get_current_principal()
        if principal is not None and not (
            principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*"
        ):
            raise PermissionError(
                "Forbidden: global transactional outbox status requires PLATFORM_ADMIN with tenant_id='*'"
            )

        if hasattr(self.episodic_store, "peek_pending_outbox"):
            pending_ops = await getattr(self.episodic_store, "peek_pending_outbox")(
                batch_size=batch_size
            )
        else:
            pending_ops = await self.episodic_store.fetch_pending_outbox(
                batch_size=batch_size
            )
        from collections import Counter

        status_counter = Counter(op.status for op in pending_ops)
        counts_by_status: dict[str, int] = dict(status_counter)
        counts_by_status["PENDING_OR_RETRY"] = status_counter.get("PENDING", 0) + status_counter.get("RETRY", 0)
        if hasattr(self.episodic_store, "_get_pool"):
            pool = await getattr(self.episodic_store, "_get_pool")()
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', '*', true)")
                    rows = await conn.fetch(
                        """
                        SELECT status, COUNT(*)::int AS cnt
                        FROM graph_transactional_outbox
                        GROUP BY status
                        """
                    )
            counts_by_status = {str(r["status"]): int(r["cnt"]) for r in rows}

        return {
            "counts_by_status": counts_by_status,
            "pending_preview_count": len(pending_ops),
            "pending_preview": [
                {
                    "outbox_id": op.outbox_id,
                    "tenant_id": op.tenant_id,
                    "operation_type": op.operation_type,
                    "status": op.status,
                    "attempts": op.attempts,
                    "last_error": op.last_error,
                }
                for op in pending_ops
            ],
        }

    async def replay_dead_letter_outbox(
        self, tenant_id: str = "*", limit: int = 100
    ) -> dict[str, Any]:
        """Re-queues DEAD_LETTER graph outbox operations back to PENDING (requires PLATFORM_ADMIN)."""
        principal = get_current_principal()
        if principal is not None:
            if not principal.has_role(MemoryRole.PLATFORM_ADMIN):
                raise PermissionError(
                    "Forbidden: replaying dead-letter outbox items requires PLATFORM_ADMIN."
                )
            if principal.tenant_id != "*":
                if tenant_id not in ("*", principal.tenant_id):
                    raise PermissionError(
                        f"Tenant isolation violation: principal '{principal.subject}' cannot replay DLQ for '{tenant_id}'."
                    )
                tenant_id = principal.tenant_id

        replayed = 0
        if hasattr(self.episodic_store, "replay_dead_letter_outbox"):
            replayed = await getattr(self.episodic_store, "replay_dead_letter_outbox")(
                tenant_id=tenant_id, limit=limit
            )
        elif hasattr(self.episodic_store, "outbox"):
            raw_ob = getattr(self.episodic_store, "outbox")
            ob_iter = raw_ob.values() if isinstance(raw_ob, dict) else raw_ob
            for op in ob_iter:
                if replayed >= limit:
                    break
                if op.status == "DEAD_LETTER" and (tenant_id == "*" or op.tenant_id == tenant_id):
                    op.status = "PENDING"
                    op.attempts = 0
                    replayed += 1
        if replayed > 0:
            self.observability.inc("outbox_dlq_replayed", replayed)
            self.background_tasks.notify_outbox()
        return {"status": "replayed", "tenant_id": tenant_id, "replayed_count": replayed}
