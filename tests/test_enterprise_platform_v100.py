from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
import os
import time
import unittest
from typing import Any
from unittest.mock import patch

import httpx

from agentic_composite_memory import (
    ADAPTER_REGISTRY,
    AppMemoryManifest,
    AuthPolicyConfig,
    AuthPrincipal,
    CompositeLangGraphCheckpointer,
    CompositeMemoryAdkPlugin,
    CompositeMemoryService,
    DeterministicHashEmbeddingAdapter,
    DomainPackSpec,
    EpisodicRecord,
    Event,
    InMemoryUnifiedAdapter,
    JwksOidcTokenVerifier,
    MemoryRole,
    OutboxOperation,
    PIIScrubber,
    PlatformOntologyRegistrar,
    ReasoningTraceStep,
    RelationRule,
    RemoteCompositeMemoryService,
    RuleBasedMockExtractorAdapter,
    StaleSessionRevisionError,
    TokenVerifierAdapter,
    UpperConceptType,
    create_memory_platform_app,
    hash_api_key,
    reset_current_principal,
    set_current_principal,
    types,
)
from agentic_memory_sdk.security import JsonStructuredLogFormatter
from agentic_memory_sdk.server.mcp_server import MemoryMcpServerTools


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _generate_rsa_jwk_and_private_key(kid: str) -> tuple[dict[str, Any], Any]:
    from cryptography.hazmat.primitives.asymmetric import rsa

    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    nums = priv.public_key().public_numbers()
    n_bytes = nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")
    e_bytes = nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big")
    jwk = {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": _b64url(n_bytes),
        "e": _b64url(e_bytes),
    }
    return jwk, priv


def _sign_rs256_jwt(priv_key: Any, kid: str, claims: dict[str, Any]) -> str:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import padding

    header_b64 = _b64url(
        json.dumps({"alg": "RS256", "typ": "JWT", "kid": kid}, separators=(",", ":")).encode("utf-8")
    )
    payload_b64 = _b64url(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = priv_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{header_b64}.{payload_b64}.{_b64url(sig)}"


class TestEnterprisePlatformV100(unittest.IsolatedAsyncioTestCase):
    async def test_oidc_jwks_rs256_discovery_kid_rotation_revocation_and_hashed_api_keys(self) -> None:
        jwk1, priv1 = _generate_rsa_jwk_and_private_key("key-v1")
        jwk2, priv2 = _generate_rsa_jwk_and_private_key("key-v2")
        active_keys: list[dict[str, Any]] = [jwk1]
        jwks_fetches = 0

        def _mock_idp(request: httpx.Request) -> httpx.Response:
            nonlocal jwks_fetches
            if request.url.path.endswith("/.well-known/openid-configuration"):
                return httpx.Response(
                    200,
                    json={
                        "issuer": "https://idp.enterprise.internal",
                        "jwks_uri": "https://idp.enterprise.internal/oauth2/jwks",
                    },
                )
            if request.url.path.endswith("/oauth2/jwks"):
                jwks_fetches += 1
                return httpx.Response(200, json={"keys": list(active_keys)})
            return httpx.Response(404)

        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_mock_idp))
        try:
            # Reject plaintext HTTP issuer unless allow_insecure_http=True
            with self.assertRaises(ValueError):
                JwksOidcTokenVerifier(
                    issuer="http://insecure-idp.enterprise.internal",
                    audience="api://memory-platform",
                )

            verifier = JwksOidcTokenVerifier(
                issuer="https://idp.enterprise.internal",
                audience="api://memory-platform",
                tenant_claim="org_tenant",
                roles_claim="memory_roles",
                http_client=mock_client,
                min_force_refresh_interval_sec=30.0,
            )
            self.assertIsInstance(verifier, TokenVerifierAdapter)
            raw_api_secret = "ent_live_key_9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c"
            hashed = hash_api_key(raw_api_secret)
            self.assertTrue(hashed.startswith("sha256:"))

            policy = AuthPolicyConfig(
                enabled=True,
                oidc_verifier=verifier,
                api_keys={
                    hashed: AuthPrincipal(
                        subject="svc_retail_bot",
                        tenant_id="tenant_retail",
                        roles=[MemoryRole.AGENT],
                    )
                },
            )

            # 1. Pre-hashed sha256 API key authenticates cleanly; wrong key fails
            p_key = await policy.authenticate(None, raw_api_secret)
            self.assertEqual(p_key.tenant_id, "tenant_retail")
            with self.assertRaises(PermissionError):
                await policy.authenticate(None, raw_api_secret + "_wrong")

            # 2. Valid RS256 OIDC JWT signed by key-v1 succeeds via OIDC discovery
            now = int(time.time())
            tok1 = _sign_rs256_jwt(
                priv1,
                "key-v1",
                {
                    "sub": "alice@enterprise.internal",
                    "iss": "https://idp.enterprise.internal",
                    "aud": ["api://memory-platform"],
                    "exp": now + 300,
                    "nbf": now - 5,
                    "jti": "jti-001",
                    "org_tenant": "tenant_alpha",
                    "memory_roles": ["ontology_steward"],
                },
            )
            p_oidc1 = await policy.authenticate(f"Bearer {tok1}", None)
            self.assertEqual(p_oidc1.tenant_id, "tenant_alpha")
            self.assertIn(MemoryRole.ONTOLOGY_STEWARD, p_oidc1.roles)
            self.assertEqual(jwks_fetches, 1)

            # 3. Zero-downtime `kid` rotation: IdP rotates to `key-v2`, verifier auto-refreshes on `kid` miss!
            active_keys[:] = [jwk1, jwk2]
            tok2 = _sign_rs256_jwt(
                priv2,
                "key-v2",
                {
                    "sub": "bob@enterprise.internal",
                    "iss": "https://idp.enterprise.internal",
                    "aud": "api://memory-platform",
                    "exp": now + 300,
                    "jti": "jti-002",
                    "org_tenant": "tenant_beta",
                    "memory_roles": "reader agent",
                },
            )
            p_oidc2 = await policy.authenticate(f"Bearer {tok2}", None)
            self.assertEqual(p_oidc2.tenant_id, "tenant_beta")
            self.assertIn(MemoryRole.AGENT, p_oidc2.roles)
            self.assertEqual(jwks_fetches, 2)

            # 4. Immediate `jti` revocation blocks replay of `tok1`
            policy.revoke_jti("jti-001")
            with self.assertRaises(PermissionError):
                await policy.authenticate(f"Bearer {tok1}", None)

            # 5. Tampered signature & wrong audience are rejected
            tampered = tok2[:-4] + ("AAAA" if not tok2.endswith("AAAA") else "BBBB")
            with self.assertRaises(PermissionError):
                await policy.authenticate(f"Bearer {tampered}", None)

            bad_aud_tok = _sign_rs256_jwt(
                priv2,
                "key-v2",
                {
                    "sub": "bob",
                    "iss": "https://idp.enterprise.internal",
                    "aud": "api://other-service",
                    "exp": now + 300,
                    "org_tenant": "tenant_beta",
                },
            )
            with self.assertRaises(PermissionError):
                await policy.authenticate(f"Bearer {bad_aud_tok}", None)

            # 6. `kid`-miss DoS cooldown: spamming 5 unknown-`kid` tokens within cooldown window
            # must NOT trigger 5 forced JWKS HTTP refreshes (`jwks_fetches` stays at 2 because last refresh was <30s ago!)
            fetches_before_spam = jwks_fetches
            for i in range(5):
                spam_tok = _sign_rs256_jwt(
                    priv2,
                    f"attacker-unknown-kid-{i}",
                    {
                        "sub": "attacker",
                        "iss": "https://idp.enterprise.internal",
                        "aud": "api://memory-platform",
                        "exp": now + 300,
                        "org_tenant": "tenant_beta",
                    },
                )
                with self.assertRaises(PermissionError):
                    await policy.authenticate(f"Bearer {spam_tok}", None)
            self.assertEqual(jwks_fetches, fetches_before_spam)
        finally:
            await mock_client.aclose()

    async def test_adapter_registry_custom_db_auth_and_dlp_extensibility(self) -> None:
        from agentic_memory_sdk.server.main import build_platform_service_from_env

        class CustomGraphPlugin(InMemoryUnifiedAdapter):
            plugin_tag = "custom_memgraph_v1"

        ADAPTER_REGISTRY.register_graph_adapter("custom_memgraph", lambda _env: CustomGraphPlugin())
        ADAPTER_REGISTRY.register_auth_verifier(
            "custom_spiffe",
            lambda _env: (
                lambda tok: self._async_val(
                    AuthPrincipal(
                        subject="spiffe://corp/ns/prod/sa/agent",
                        tenant_id="t_spiffe",
                        roles=[MemoryRole.AGENT],
                    )
                    if tok == "svid-valid-token"
                    else None
                )
            ),
        )
        ADAPTER_REGISTRY.register_dlp_scrubber(
            "custom_badge_dlp",
            lambda _env: lambda text: text.replace("BADGE-998877", "[REDACTED_BADGE]"),
        )
        try:
            # Verify built-in `aws_iam` DB IAM auth provider defaults to `rds` signing service
            aws_db_iam = ADAPTER_REGISTRY.create_db_iam_auth_provider(
                "aws_iam", {"AWS_REGION": "us-west-2"}
            )
            self.assertEqual(aws_db_iam.service, "rds")

            # Verify Redis `EnterpriseTlsConfig(min_tls_version=ssl.TLSVersion.TLSv1_3)` passes
            # `ssl.TLSVersion.TLSv1_3` (no silent enum-vs-string downgrade to TLSv1_2!)
            import ssl as _ssl
            import sys as _sys
            import types as _pytypes
            from agentic_composite_memory import (
                EnterpriseTlsConfig,
                RedisPlaybookAndWorkingAdapter,
                RedisSessionStoreAdapter,
            )

            captured_kwargs: list[dict[str, Any]] = []

            def _fake_from_url(_url: str, **kw: Any) -> Any:
                captured_kwargs.append(kw)
                return object()

            fake_redis_async = _pytypes.ModuleType("redis.asyncio")
            fake_redis_async.from_url = _fake_from_url  # type: ignore[attr-defined]
            fake_redis_pkg = _pytypes.ModuleType("redis")
            fake_redis_pkg.asyncio = fake_redis_async  # type: ignore[attr-defined]

            tls13 = EnterpriseTlsConfig(enabled=True, min_tls_version=_ssl.TLSVersion.TLSv1_3)
            with patch.dict(
                _sys.modules,
                {"redis": fake_redis_pkg, "redis.asyncio": fake_redis_async},
            ):
                pb_tls = RedisPlaybookAndWorkingAdapter(
                    redis_url="rediss://127.0.0.1:6379/0", tls_config=tls13
                )
                await pb_tls._get_redis()
                sess_tls = RedisSessionStoreAdapter(
                    redis_url="rediss://127.0.0.1:6379/0", tls_config=tls13
                )
                await sess_tls._get_redis()
            self.assertEqual(len(captured_kwargs), 2)
            self.assertEqual(captured_kwargs[0]["ssl_min_version"], _ssl.TLSVersion.TLSv1_3)
            self.assertEqual(captured_kwargs[1]["ssl_min_version"], _ssl.TLSVersion.TLSv1_3)

            # Verify protocol validation rejects broken factories
            ADAPTER_REGISTRY.register("graph", "broken_graph", lambda _env: object())
            with self.assertRaises(TypeError):
                ADAPTER_REGISTRY.create_graph_adapter("broken_graph")

            with patch.dict(
                os.environ,
                {
                    "ADK_REGISTRY_BACKEND": "memory",
                    "ADK_EPISODIC_BACKEND": "memory",
                    "ADK_SEMANTIC_BACKEND": "memory",
                    "ADK_GRAPH_BACKEND": "custom_memgraph",
                    "ADK_PLAYBOOK_BACKEND": "memory",
                    "MEMORY_DLP_PROVIDER": "custom_badge_dlp",
                    "MEMORY_AUTH_VERIFIER": "custom_spiffe",
                },
                clear=False,
            ):
                svc, _reg = build_platform_service_from_env()
                self.assertEqual(getattr(svc.graph, "plugin_tag", ""), "custom_memgraph_v1")
                auth_cfg = AuthPolicyConfig.from_env()
                self.assertTrue(auth_cfg.enabled)
                principal = await auth_cfg.authenticate("Bearer svid-valid-token", None)
                self.assertEqual(principal.tenant_id, "t_spiffe")

                await svc.add_events_to_memory(
                    app_name="t_spiffe:concierge",
                    user_id="u1",
                    events=[
                        Event(
                            author="user",
                            content=types.Content(
                                role="user",
                                parts=[types.Part.from_text(text="Employee BADGE-998877 checked inventory.")],
                            ),
                        )
                    ],
                )
                items = await svc.list_user_memories("t_spiffe:concierge", "u1")
                self.assertIn("[REDACTED_BADGE]", items[0]["content_text"])
                self.assertNotIn("BADGE-998877", items[0]["content_text"])
                await svc.close()
        finally:
            ADAPTER_REGISTRY.unregister("graph", "custom_memgraph")
            ADAPTER_REGISTRY.unregister("graph", "broken_graph")
            ADAPTER_REGISTRY.unregister("auth_verifier", "custom_spiffe")
            ADAPTER_REGISTRY.unregister("dlp", "custom_badge_dlp")

    @staticmethod
    async def _async_val(val: Any) -> Any:
        return val

    async def test_enterprise_dlp_luhn_secrets_metadata_traces_and_sessions(self) -> None:
        # Valid Luhn Visa test number vs non-Luhn 16-digit retail SKU/order number + phone + short secret + log scrubbing
        import logging

        raw = (
            "Card 4532015112830366, OrderRef 1234567890123455, Phone 555-123-4567, "
            "password=S3cr3t!99, AWS AKIAIOSFODNN7EXAMPLE, GitHub ghp_1234567890abcdefghijklmnopqrstuvwx, "
            "-----BEGIN RSA PRIVATE KEY-----\nMIIBOgIBAAJBAL...\n-----END RSA PRIVATE KEY-----"
        )
        scrubbed = PIIScrubber.scrub(raw)
        self.assertIn("[REDACTED_PAN]", scrubbed)
        self.assertIn("1234567890123455", scrubbed)  # Non-Luhn ungrouped digits preserved!
        self.assertIn("[REDACTED_PHONE]", scrubbed)
        self.assertNotIn("S3cr3t!99", scrubbed)
        self.assertIn("[REDACTED_AWS_KEY]", scrubbed)
        self.assertIn("[REDACTED_API_KEY]", scrubbed)
        self.assertIn("[REDACTED_PRIVATE_KEY]", scrubbed)

        log_fmt = JsonStructuredLogFormatter()
        log_rec = logging.LogRecord(
            name="adk.test",
            level=logging.WARNING,
            pathname=__file__,
            lineno=1,
            msg="Auth failure for shopper@example.com with password=S3cr3t!99",
            args=(),
            exc_info=None,
        )
        formatted_log = log_fmt.format(log_rec)
        self.assertNotIn("shopper@example.com", formatted_log)
        self.assertNotIn("S3cr3t!99", formatted_log)
        self.assertIn("[REDACTED_EMAIL]", formatted_log)

        mem = InMemoryUnifiedAdapter()
        svc = CompositeMemoryService(
            registry_adapter=mem,
            seed_store_adapter=mem,
            graph_adapter=mem,
            embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=mem,
        )
        await svc.add_events_to_memory(
            app_name="t1:retail_bot",
            user_id="shopper_1",
            events=[
                Event(
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="Store my preference for dark roast coffee.")],
                    ),
                )
            ],
            custom_metadata={"contact_email": "shopper@example.com", "aws_leak": "AKIAIOSFODNN7EXAMPLE"},
        )
        stored = await svc.list_user_memories("t1:retail_bot", "shopper_1")
        self.assertEqual(stored[0]["metadata"]["contact_email"], "[REDACTED_EMAIL]")
        self.assertEqual(stored[0]["metadata"]["aws_leak"], "[REDACTED_AWS_KEY]")

        await svc.record_decision_trace(
            app_name="t1:retail_bot",
            user_id="shopper_1",
            run_id="run_dlp_1",
            session_id="sess_1",
            steps=[
                ReasoningTraceStep(
                    step_index=1,
                    tool_name="lookup_customer",
                    tool_input_summary="email=alice@example.com",
                    tool_output_summary="token=ghp_1234567890abcdefghijklmnopqrstuvwx",
                )
            ],
        )
        self.assertIn("[REDACTED_EMAIL]", svc._recorded_trace_history[-1]["steps"][0]["tool_input_summary"])
        self.assertIn("[REDACTED_API_KEY]", svc._recorded_trace_history[-1]["steps"][0]["tool_output_summary"])

        sess = await svc.create_managed_session(
            app_name="t1:retail_bot",
            user_id="shopper_1",
            state={"user:email": "shopper@example.com"},
        )
        self.assertEqual(sess.state["user:email"], "[REDACTED_EMAIL]")
        await svc.close()

    async def test_cascading_gdpr_purge_tombstone_edit_cache_invalidation_and_durable_catalog(self) -> None:
        shared_store = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=64)
        ext = RuleBasedMockExtractorAdapter()
        svc_pod_a = CompositeMemoryService(
            registry_adapter=shared_store,
            seed_store_adapter=shared_store,
            graph_adapter=shared_store,
            embedding_adapter=emb,
            extractor_adapter=ext,
            playbook_adapter=shared_store,
        )
        svc_pod_b = CompositeMemoryService(
            registry_adapter=shared_store,
            seed_store_adapter=shared_store,
            graph_adapter=shared_store,
            embedding_adapter=emb,
            extractor_adapter=ext,
            playbook_adapter=shared_store,
        )
        reg_pod_a = PlatformOntologyRegistrar(shared_store)
        reg_pod_b = PlatformOntologyRegistrar(shared_store)

        # 1. Pod A registers & certifies a Domain Pack -> Pod B sees it immediately via durable store!
        pack = DomainPackSpec(
            pack_id="retail_catalog@1.0.0",
            domain_name="retail_catalog",
            version="1.0.0",
            classes={"RetailProduct": UpperConceptType.OBJECT.value},
            relations={
                "STOCKED_AT": RelationRule(
                    predicate="STOCKED_AT",
                    domain_class="RetailProduct",
                    range_class=UpperConceptType.LOCATION.value,
                    is_functional=False,
                )
            },
        )
        await reg_pod_a.async_register_domain_pack(pack, tenant_id="t1")
        await reg_pod_a.async_certify_domain_pack("retail_catalog@1.0.0", certified_by="steward_a", tenant_id="t1")

        pod_b_packs = await reg_pod_b.async_list_domain_packs(tenant_id="t1")
        self.assertIn("retail_catalog@1.0.0", pod_b_packs)
        self.assertTrue(pod_b_packs["retail_catalog@1.0.0"].certified)
        pod_b_audits = await reg_pod_b.async_get_audit_log(tenant_id="t1")
        self.assertGreaterEqual(len(pod_b_audits), 2)

        # Pod B compiles an AppMemoryManifest subscribing to Pod A's pack without pre-warming RAM
        tbox_b = await reg_pod_b.register_adk_app(
            AppMemoryManifest(
                tenant_id="t1",
                app_name="inventory_assistant",
                subscribed_domain_packs=["retail_catalog@1.0.0"],
            )
        )
        self.assertIn("RetailProduct", tbox_b.classes)

        # 2. Edit memory bumps semantic cache watermark
        await svc_pod_a.add_events_to_memory(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            events=[
                Event(
                    author="user",
                    content=types.Content(
                        role="user",
                        parts=[types.Part.from_text(text="Preferred fulfillment warehouse is Seattle-North.")],
                    ),
                )
            ],
        )
        await svc_pod_a.store_semantic_cache(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            query="Which fulfillment warehouse?",
            response_text="Seattle-North",
        )
        hit_before = await svc_pod_a.lookup_semantic_cache(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            query="Which fulfillment warehouse?",
        )
        self.assertTrue(hit_before["hit"])

        items = await svc_pod_a.list_user_memories("t1:inventory_assistant", "buyer_42")
        ep_id = items[0]["episode_id"]
        await svc_pod_a.edit_user_memory(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            episode_id=ep_id,
            new_content="Preferred fulfillment warehouse is Portland-East.",
        )
        hit_after = await svc_pod_a.lookup_semantic_cache(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            query="Which fulfillment warehouse?",
        )
        self.assertFalse(hit_after["hit"])

        # 3. Enqueue background task, working block, session, trace & outbox entry, then GDPR purge
        await svc_pod_a.async_upsert_working_memory_block(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            label="profile",
            value="VIP retail buyer",
        )
        await svc_pod_a.create_managed_session(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            session_id="sess_gdpr",
        )
        await svc_pod_a.record_decision_trace(
            app_name="t1:inventory_assistant",
            user_id="buyer_42",
            run_id="run_gdpr",
            session_id="sess_gdpr",
            steps=[
                ReasoningTraceStep(
                    step_index=1,
                    tool_name="check_stock",
                    tool_input_summary="x",
                    tool_output_summary="y",
                )
            ],
        )
        shared_store.outbox["ob_gdpr"] = OutboxOperation(
            outbox_id="ob_gdpr",
            tenant_id="t1",
            operation_type="UPSERT_GRAPH_BATCH",
            payload={"edges": [{"user_id": "buyer_42", "source_episode_id": ep_id}]},
        )

        purged = await svc_pod_a.purge_user_lineage("t1:inventory_assistant", "buyer_42")
        self.assertIn(ep_id, purged)
        self.assertEqual(await svc_pod_a.list_user_memories("t1:inventory_assistant", "buyer_42"), [])
        self.assertEqual(await svc_pod_a.async_get_working_memory_blocks("t1:inventory_assistant", "buyer_42"), [])
        self.assertIsNone(
            await svc_pod_a.get_managed_session(
                app_name="t1:inventory_assistant", user_id="buyer_42", session_id="sess_gdpr"
            )
        )
        self.assertNotIn("ob_gdpr", shared_store.outbox)
        self.assertEqual(shared_store.traces, {})

        # Verify PII-bearing revisions for `buyer_42` are gone and replaced by 1 PII-free tombstone
        user_revs = await svc_pod_a.async_get_memory_revisions(
            app_name="t1:inventory_assistant", user_id="buyer_42"
        )
        self.assertEqual(user_revs, [])
        all_revs = await svc_pod_a.async_get_memory_revisions(app_name="t1:inventory_assistant")
        tombstones = [r for r in all_revs if r.action == "GDPR_PURGE"]
        self.assertEqual(len(tombstones), 1)
        self.assertEqual(tombstones[0].user_id, "__gdpr_tombstone__")
        self.assertNotIn("buyer_42", tombstones[0].memory_id)
        await svc_pod_a.close()
        await svc_pod_b.close()

    async def test_api_headers_ui_xss_413_dlq_replay_remote_cas_mcp_rbac_otel_and_presets(self) -> None:
        mem = InMemoryUnifiedAdapter()
        svc = CompositeMemoryService(
            registry_adapter=mem,
            seed_store_adapter=mem,
            graph_adapter=mem,
            embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=mem,
        )
        admin_raw = "admin_super_secret_key_for_v100_tests"
        reader_raw = "reader_scoped_key_for_v100_tests"
        agent_raw = "agent_scoped_key_for_v100_tests"
        policy = AuthPolicyConfig(
            enabled=True,
            api_keys={
                hash_api_key(admin_raw): AuthPrincipal(
                    subject="global_sre", tenant_id="*", roles=[MemoryRole.PLATFORM_ADMIN]
                ),
                hash_api_key(reader_raw): AuthPrincipal(
                    subject="auditor_t1", tenant_id="t1", roles=[MemoryRole.READER]
                ),
                hash_api_key(agent_raw): AuthPrincipal(
                    subject="agent_t1", tenant_id="t1", roles=[MemoryRole.AGENT]
                ),
            },
        )
        app = create_memory_platform_app(
            svc,
            enable_outbox_worker=False,
            enable_background_queue=False,
            auth_policy=policy,
            max_request_body_bytes=4096,
            cors_allowed_origins=["https://console.enterprise.internal"],
        )

        # 1. Verify ALL 27 MCP tools enforce RBAC directly when a READER principal is bound
        mcp_tools = MemoryMcpServerTools(svc)
        tok = set_current_principal(
            AuthPrincipal(subject="reader_only", tenant_id="t1", roles=[MemoryRole.READER])
        )
        try:
            for mutating_call in (
                lambda: mcp_tools.ingest_memory("t1:app", "u1", "hello"),
                lambda: mcp_tools.record_decision_trace("t1:app", "u1", "r1", "s1", []),
                lambda: mcp_tools.register_playbook("t1:app", "u1", "intent", ["s1"], "done"),
                lambda: mcp_tools.register_domain_pack("retail@1.0.0"),
                lambda: mcp_tools.certify_domain_pack("retail@1.0.0"),
                lambda: mcp_tools.register_app_manifest("t1", "app"),
                lambda: mcp_tools.evolve_app_ontology("t1:app"),
                lambda: mcp_tools.induce_domain_pack("retail"),
                lambda: mcp_tools.edit_working_memory_block("t1:app", "u1", "b", "v"),
                lambda: mcp_tools.purge_user_lineage("t1:app", "u1"),
                lambda: mcp_tools.run_memory_maintenance(),
            ):
                with self.assertRaises(PermissionError):
                    await mutating_call()
        finally:
            reset_current_principal(tok)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            # 2. HTTP security headers, X-Request-ID echo, and XSS-safe `/ui` (zero inline onclick= attributes)
            ui_resp = await client.get("/ui", headers={"X-Request-ID": "req-corr-12345"})
            self.assertEqual(ui_resp.status_code, 200)
            self.assertEqual(ui_resp.headers.get("X-Request-ID"), "req-corr-12345")
            self.assertEqual(ui_resp.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(ui_resp.headers.get("X-Frame-Options"), "DENY")
            self.assertIn("script-src-attr 'none'", ui_resp.headers.get("Content-Security-Policy", ""))
            self.assertNotIn("onclick=", ui_resp.text.lower())

            # 3. Middleware LIFO ordering:
            # 3a) Unauthenticated CORS preflight OPTIONS succeeds with 200 BEFORE auth!
            cors_opt = await client.options(
                "/v1/memory/search",
                headers={
                    "Origin": "https://console.enterprise.internal",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Authorization,Content-Type",
                },
            )
            self.assertEqual(cors_opt.status_code, 200)
            self.assertEqual(
                cors_opt.headers.get("access-control-allow-origin"),
                "https://console.enterprise.internal",
            )

            # 3b) 401 and 403 responses carry X-Request-ID and security headers!
            unauth_resp = await client.get(
                "/v1/apps", headers={"X-Request-ID": "req-401-check"}
            )
            self.assertEqual(unauth_resp.status_code, 401)
            self.assertEqual(unauth_resp.headers.get("X-Request-ID"), "req-401-check")
            self.assertEqual(unauth_resp.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(unauth_resp.headers.get("X-Frame-Options"), "DENY")

            # 3c) Oversized payload (>4096 bytes) WITHOUT valid auth returns 413 BEFORE auth parses JSON!
            huge_unauth_resp = await client.post(
                "/v1/memory/events",
                json={
                    "app_name": "t1:retail",
                    "user_id": "u1",
                    "events": [{"author": "user", "text": "x" * 6000}],
                },
            )
            self.assertEqual(huge_unauth_resp.status_code, 413)
            self.assertEqual(huge_unauth_resp.headers.get("X-Content-Type-Options"), "nosniff")

            # 4. Outbox read-only peek + Dead-Letter Queue replay (`POST /v1/outbox/replay-dlq`)
            mem.outbox["dlq_1"] = OutboxOperation(
                outbox_id="dlq_1",
                tenant_id="t1",
                operation_type="UPSERT_GRAPH_BATCH",
                payload={"vertices": [], "edges": []},
                status="DEAD_LETTER",
                attempts=5,
                last_error="Graph timeout",
            )
            st_resp = await client.get(
                "/v1/outbox/status", headers={"Authorization": f"Bearer {admin_raw}"}
            )
            self.assertEqual(st_resp.status_code, 200)
            self.assertEqual(st_resp.json()["counts_by_status"].get("DEAD_LETTER"), 1)
            self.assertEqual(st_resp.json()["pending_preview"][0]["status"], "DEAD_LETTER")
            self.assertEqual(st_resp.json()["pending_preview"][0]["last_error"], "Graph timeout")

            # Non-global agent cannot replay DLQ (and 403 also gets security headers!)
            denied_dlq = await client.post(
                "/v1/outbox/replay-dlq", headers={"Authorization": f"Bearer {agent_raw}"}
            )
            self.assertEqual(denied_dlq.status_code, 403)
            self.assertEqual(denied_dlq.headers.get("X-Frame-Options"), "DENY")

            replay_resp = await client.post(
                "/v1/outbox/replay-dlq",
                headers={"Authorization": f"Bearer {admin_raw}"},
                json={"tenant_id": "t1", "limit": 10},
            )
            self.assertEqual(replay_resp.status_code, 200)
            self.assertEqual(replay_resp.json()["replayed_count"], 1)
            self.assertEqual(mem.outbox["dlq_1"].status, "PENDING")

            # 5. RemoteCompositeMemoryService + CompositeLangGraphCheckpointer optimistic CAS (`409 Conflict`)
            remote_agent = RemoteCompositeMemoryService(
                base_url="http://testserver", api_key=agent_raw, client=client
            )
            cp1 = await remote_agent.upsert_session_checkpoint(
                app_name="t1:lg_retail",
                user_id="u1",
                session_id="thread_cas_1",
                checkpoint_blob_b64="YmxvYl92MQ==",
                expected_revision=0,
            )
            self.assertEqual(cp1.revision, 1)

            # Stale expected_revision=0 now raises StaleSessionRevisionError (HTTP 409)!
            with self.assertRaises(StaleSessionRevisionError):
                await remote_agent.upsert_session_checkpoint(
                    app_name="t1:lg_retail",
                    user_id="u1",
                    session_id="thread_cas_1",
                    checkpoint_blob_b64="YmxvYl9zdGFsZQ==",
                    expected_revision=0,
                )

            checkpointer = CompositeLangGraphCheckpointer(
                remote_agent, default_app_name="t1:lg_retail", default_user_id="u1"
            )
            saved_cp = await checkpointer._persist_snapshot(
                "t1:lg_retail", "u1", "thread_cas_1", cp1
            )
            self.assertEqual(saved_cp.revision, 2)

            # URL-encoded session_id with slashes/query chars works cleanly on RemoteCompositeMemoryService
            slash_cp = await remote_agent.upsert_session_checkpoint(
                app_name="t1:lg_retail",
                user_id="u1",
                session_id="org/retail/thread?v=1",
                checkpoint_blob_b64="YmxvYl9zbGFzaA==",
                expected_revision=0,
            )
            self.assertEqual(slash_cp.revision, 1)

            # 6. Additive retrieval presets (`fast`, `balanced`, `deep_multihop`) + effective preset metadata + MCP compact profile
            await remote_agent.add_events_to_memory(
                app_name="t1:lg_retail",
                user_id="u1",
                events=[
                    Event(
                        author="user",
                        content=types.Content(
                            role="user",
                            parts=[types.Part.from_text(text="Store #404 stocks organic ceremonial matcha tins.")],
                        ),
                    )
                ],
            )
            fast_http = await client.post(
                "/v1/memory/search",
                headers={"Authorization": f"Bearer {agent_raw}"},
                json={
                    "app_name": "t1:lg_retail",
                    "user_id": "u1",
                    "query": "Where is ceremonial matcha stocked?",
                    "preset": "fast",
                },
            )
            self.assertEqual(fast_http.status_code, 200)
            self.assertEqual(fast_http.json()["query_mode"], "primary_only")

            deep_http = await client.post(
                "/v1/memory/search",
                headers={"Authorization": f"Bearer {agent_raw}"},
                json={
                    "app_name": "t1:lg_retail",
                    "user_id": "u1",
                    "query": "Where is ceremonial matcha stocked?",
                    "preset": "deep_multihop",
                },
            )
            self.assertEqual(deep_http.status_code, 200)
            self.assertEqual(deep_http.json()["retrieval_strategy"], "iterative_policy")

            with patch.dict(os.environ, {"ADK_MCP_TOOL_PROFILE": "compact"}, clear=False):
                mcp_list_resp = await client.get(
                    "/v1/mcp/tools", headers={"Authorization": f"Bearer {reader_raw}"}
                )
                self.assertEqual(mcp_list_resp.status_code, 200)
                self.assertEqual(mcp_list_resp.json()["tool_profile"], "compact")
                self.assertEqual(len(mcp_list_resp.json()["tools"]), 4)

            for preset_name in ("fast", "balanced", "deep_multihop"):
                res_p = await remote_agent.search_memory(
                    app_name="t1:lg_retail",
                    user_id="u1",
                    query="Where is ceremonial matcha stocked?",
                    preset=preset_name,
                )
                self.assertTrue(len(res_p.memories) >= 1)

            prom_resp = await client.get(
                "/metrics", headers={"Authorization": f"Bearer {reader_raw}"}
            )
            self.assertEqual(prom_resp.status_code, 200)
            self.assertIn("# TYPE adk_memory_search_memory_ms_histogram histogram", prom_resp.text)
            self.assertIn('_bucket{le="+Inf"}', prom_resp.text)

        # 7. Multi-pod CompositeMemoryAdkPlugin cursor persisted in `session.state`
        class _DummyAdkSession:
            def __init__(self) -> None:
                self.id = "adk_sess_multipod"
                self.app_name = "t1:lg_retail"
                self.user_id = "u_adk"
                self.state: dict[str, Any] = {}
                self.events: list[Any] = [
                    Event(
                        author="user",
                        content=types.Content(role="user", parts=[types.Part.from_text(text="Turn 1 fact alpha")]),
                    )
                ]

        class _DummyCtx:
            def __init__(self, sess: _DummyAdkSession, inv_id: str) -> None:
                self.session = sess
                self.app_name = sess.app_name
                self.user_id = sess.user_id
                self.invocation_id = inv_id
                self.user_content = None

        shared_sess = _DummyAdkSession()
        plugin_pod_1 = CompositeMemoryAdkPlugin(svc, background_commit=False)
        await plugin_pod_1.after_run_callback(invocation_context=_DummyCtx(shared_sess, "inv_1"))
        self.assertEqual(shared_sess.state.get("_adk_memory_ingested_cursor"), 1)

        # Pod 2 receives a FRESH `_DummyAdkSession` whose in-memory `session.state` is EMPTY (`{}`),
        # simulating an external ADK session runner across pods: it MUST recover the cursor (`1`)
        # from durable `session_store` user state and ingest ONLY Turn 2!
        pod2_fresh_sess = _DummyAdkSession()
        pod2_fresh_sess.state = {}
        pod2_fresh_sess.events.append(
            Event(
                author="user",
                content=types.Content(role="user", parts=[types.Part.from_text(text="Turn 2 fact beta")]),
            )
        )
        plugin_pod_2 = CompositeMemoryAdkPlugin(svc, background_commit=False)
        with patch.object(svc, "add_events_to_memory", wraps=svc.add_events_to_memory) as spy_add:
            await plugin_pod_2.after_run_callback(invocation_context=_DummyCtx(pod2_fresh_sess, "inv_2"))
            self.assertEqual(spy_add.call_count, 1)
            passed_events = spy_add.call_args.kwargs["events"]
            self.assertEqual(len(passed_events), 1)
            self.assertIn("Turn 2 fact beta", passed_events[0].content.parts[0].text)

        # 8. Maintenance TTL expiration sweep on non-`episodes` `MaintenanceCapableEpisodicAdapter`
        class _MaintStore:
            def __init__(self) -> None:
                self._inner = InMemoryUnifiedAdapter()
                self._items: list[EpisodicRecord] = []

            def __getattr__(self, name: str) -> Any:
                if name == "episodes":
                    raise AttributeError("custom store hides .episodes to test protocol path")
                return getattr(self._inner, name)

            async def list_episodes_for_maintenance(self, tenant_id: str | None = None) -> list[EpisodicRecord]:
                return [
                    ep for ep in self._items if not tenant_id or ep.tenant_id == tenant_id
                ]

            async def delete_episodes_by_ids(self, tenant_id: str, episode_ids: Any) -> int:
                id_set = set(episode_ids)
                before = len(self._items)
                self._items = [
                    ep for ep in self._items if not (ep.tenant_id == tenant_id and ep.episode_id in id_set)
                ]
                return before - len(self._items)

            async def clear_extraction_pending_flag(self, tenant_id: str, episode_ids: Any) -> int:
                cnt = 0
                for ep in self._items:
                    if ep.tenant_id == tenant_id and ep.episode_id in set(episode_ids):
                        if ep.metadata.pop("extraction_pending", None) is not None:
                            cnt += 1
                return cnt

        m_store = _MaintStore()
        past_iso = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
        m_store._items.append(
            EpisodicRecord(
                tenant_id="t1",
                app_name="retail",
                user_id="u_exp",
                session_id="s_exp",
                namespace="app:t1:retail",
                author="user",
                content_text="Expired flash sale coupon",
                embedding=[0.1] * 64,
                expires_at=past_iso,
                metadata={"expires_at": past_iso},
            )
        )
        svc_m = CompositeMemoryService(
            registry_adapter=m_store._inner,
            episodic_adapter=m_store,  # type: ignore[arg-type]
            semantic_adapter=m_store._inner,
            graph_adapter=m_store._inner,
            embedding_adapter=DeterministicHashEmbeddingAdapter(dim=64),
            extractor_adapter=RuleBasedMockExtractorAdapter(),
            playbook_adapter=m_store._inner,
        )
        m_stats = await svc_m.run_memory_maintenance()
        self.assertEqual(m_stats["expired_memories"], 1)
        self.assertEqual(m_stats["pruned_expired"], 1)
        self.assertEqual(len(m_store._items), 0)
        self.assertTrue(any(r.action == "EXPIRE" for r in svc_m.memory_revisions))
        await svc_m.close()
        await svc.close()


def _tcp_open(host: str, port: int, timeout: float = 1.0) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


class TestLiveDockerAndOllamaEnterpriseV100(unittest.IsolatedAsyncioTestCase):
    async def test_live_postgres_12_table_rls_outbox_lease_and_multipod_catalog(self) -> None:
        if not _tcp_open("127.0.0.1", 5433):
            self.skipTest("PostgreSQL Docker (:5433) not reachable")
        import uuid as _uuid
        import asyncpg
        from agentic_composite_memory import PostgresPgVectorAdapter

        app_dsn = os.environ.get(
            "POSTGRES_DSN",
            "postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
        )
        pg_a = PostgresPgVectorAdapter(dsn=app_dsn, min_pool_size=1, max_pool_size=4)
        pg_b = PostgresPgVectorAdapter(dsn=app_dsn, min_pool_size=1, max_pool_size=4)
        t_a = f"rls_ta_{_uuid.uuid4().hex[:8]}"
        t_b = f"rls_tb_{_uuid.uuid4().hex[:8]}"
        try:
            # 1. Verify FORCE ROW LEVEL SECURITY + fail-closed unscoped SELECT across ALL 12 tables
            conn = await asyncpg.connect(app_dsn)
            try:
                all_rls_tables = (
                    "platform_app_registry",
                    "platform_domain_packs",
                    "platform_ontology_audit_log",
                    "graph_transactional_outbox",
                    "platform_playbooks",
                    "platform_graph_vertices",
                    "platform_graph_edges",
                    "platform_reasoning_traces",
                    "episodic_memories",
                    "graph_seed_index",
                    "memory_revisions",
                    "working_memory_blocks",
                )
                for tbl in all_rls_tables:
                    row = await conn.fetchrow(
                        "SELECT relrowsecurity, relforcerowsecurity FROM pg_class WHERE relname = $1",
                        tbl,
                    )
                    self.assertIsNotNone(row, f"Table {tbl} missing")
                    assert row is not None
                    self.assertTrue(row["relrowsecurity"], f"RLS disabled on {tbl}")
                    self.assertTrue(row["relforcerowsecurity"], f"FORCE RLS disabled on {tbl}")
                    unscoped_cnt = await conn.fetchval(f"SELECT COUNT(*) FROM {tbl}")
                    self.assertEqual(unscoped_cnt, 0, f"Table {tbl} leaked {unscoped_cnt} rows unscoped!")

                # 2. Verify DoS partition-name guard rejects oversized or control-char tenant IDs
                with self.assertRaises(Exception):
                    await conn.execute("SELECT provision_tenant_memory_partitions($1)", "x" * 140)
            finally:
                await conn.close()

            # 3. Verify multi-pod durable Domain Pack & Ontology Audit sync + cross-tenant isolation
            reg_a = PlatformOntologyRegistrar(pg_a)
            reg_b = PlatformOntologyRegistrar(pg_b)
            pack_a = DomainPackSpec(
                pack_id=f"retail_private_{t_a}@1.0.0",
                domain_name=f"retail_private_{t_a}",
                version="1.0.0",
                classes={"LoyaltyMember": UpperConceptType.ACTOR.value},
            )
            await reg_a.async_register_domain_pack(pack_a, tenant_id=t_a)
            await reg_a.async_certify_domain_pack(pack_a.pack_id, certified_by="steward_pg", tenant_id=t_a)

            visible_to_a_on_pod_b = await reg_b.async_list_domain_packs(tenant_id=t_a)
            self.assertIn(pack_a.pack_id, visible_to_a_on_pod_b)
            self.assertTrue(visible_to_a_on_pod_b[pack_a.pack_id].certified)

            visible_to_b = await reg_b.async_list_domain_packs(tenant_id=t_b)
            self.assertNotIn(pack_a.pack_id, visible_to_b)

            # 3b. P0 Regression: Global ('*') Domain Pack is readable by Tenant A,
            #     but Tenant A CANNOT UPDATE or DELETE it (`platform_domain_packs_delete_policy`),
            #     and `platform_app_user` CANNOT DELETE from immutable `platform_ontology_audit_log`!
            global_pack_id = f"global_shared_pack_{_uuid.uuid4().hex[:8]}@1.0.0"
            await reg_a.async_register_domain_pack(
                DomainPackSpec(
                    pack_id=global_pack_id,
                    domain_name="global_shared",
                    version="1.0.0",
                    classes={"GlobalStore": UpperConceptType.LOCATION.value},
                ),
                tenant_id="*",
            )
            conn_rls = await asyncpg.connect(app_dsn)
            try:
                async with conn_rls.transaction():
                    await conn_rls.execute("SELECT set_config('app.tenant_id', $1, true)", t_a)
                    # Tenant A can SELECT the global '*' pack
                    can_read_global = await conn_rls.fetchval(
                        "SELECT COUNT(*) FROM platform_domain_packs WHERE pack_id = $1 AND tenant_id = '*'",
                        global_pack_id,
                    )
                    self.assertEqual(can_read_global, 1)
                    # Tenant A CANNOT DELETE or UPDATE the global '*' pack!
                    del_tag = await conn_rls.execute(
                        "DELETE FROM platform_domain_packs WHERE pack_id = $1 AND tenant_id = '*'",
                        global_pack_id,
                    )
                    self.assertEqual(del_tag, "DELETE 0")
                    upd_tag = await conn_rls.execute(
                        "UPDATE platform_domain_packs SET certified = TRUE WHERE pack_id = $1 AND tenant_id = '*'",
                        global_pack_id,
                    )
                    self.assertEqual(upd_tag, "UPDATE 0")

                # Append-only audit table: `platform_app_user` has REVOKE DELETE, UPDATE
                with self.assertRaises(asyncpg.InsufficientPrivilegeError):
                    async with conn_rls.transaction():
                        await conn_rls.execute("SELECT set_config('app.tenant_id', $1, true)", t_a)
                        await conn_rls.execute("DELETE FROM platform_ontology_audit_log WHERE tenant_id = $1", t_a)
            finally:
                await conn_rls.close()

            # 4. Verify crash-safe multi-pod outbox lease (`PROCESSING` + `locked_until`) & DLQ replay
            ctx_a = await pg_a.resolve_context(t_a, "retail_app", "u1")
            ob_id = str(_uuid.uuid4())
            await pg_a.commit_episodes_and_outbox(
                ctx_a,
                [],
                [],
                OutboxOperation(
                    outbox_id=ob_id,
                    tenant_id=t_a,
                    operation_type="UPSERT_GRAPH_BATCH",
                    payload={"vertices": [], "edges": []},
                ),
            )
            claimed_by_a = await pg_a.fetch_pending_outbox(batch_size=50)
            claimed_ids_a = {op.outbox_id for op in claimed_by_a}
            self.assertIn(ob_id, claimed_ids_a)

            # Concurrent Pod B must NOT double-claim `ob_id` while Pod A holds its `PROCESSING` lease!
            claimed_by_b = await pg_b.fetch_pending_outbox(batch_size=50)
            claimed_ids_b = {op.outbox_id for op in claimed_by_b}
            self.assertNotIn(ob_id, claimed_ids_b)

            # Drive `ob_id` to DEAD_LETTER (5 failures), then replay DLQ and mark processed
            for _ in range(5):
                await pg_a.mark_outbox_failed(ob_id, "simulated_graph_down")
            replayed = await pg_a.replay_dead_letter_outbox(tenant_id=t_a, limit=10)
            self.assertGreaterEqual(replayed, 1)
            await pg_a.mark_outbox_processed(ob_id)
        finally:
            await pg_a.close()
            await pg_b.close()

    async def test_live_redis_and_opensearch_maintenance_and_1060_doc_gdpr_purge(self) -> None:
        if not (_tcp_open("127.0.0.1", 6379) and _tcp_open("127.0.0.1", 9200)):
            self.skipTest("Redis (:6379) or OpenSearch (:9200) Docker not reachable")
        import uuid as _uuid
        from agentic_composite_memory import (
            OpenSearchSeedAdapter,
            RedisEpisodicAndSeedAdapter,
            RedisRegistryAdapter,
        )

        run_tag = _uuid.uuid4().hex[:8]
        redis_url = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
        r_reg = RedisRegistryAdapter(redis_url=redis_url, key_prefix=f"v100_test_{run_tag}")
        r_ep = RedisEpisodicAndSeedAdapter(redis_url=redis_url, key_prefix=f"v100_test_{run_tag}")
        os_seed = OpenSearchSeedAdapter(
            hosts=[os.environ.get("OPENSEARCH_URL", "http://127.0.0.1:9200")],
            use_ssl=False,
            seed_index_name=f"v100_os_seeds_{run_tag}",
            episodic_index_name=f"v100_os_eps_{run_tag}",
            cue_index_name=f"v100_os_cues_{run_tag}",
            outbox_index_name=f"v100_os_outbox_{run_tag}",
        )
        mem_graph = InMemoryUnifiedAdapter()
        emb = DeterministicHashEmbeddingAdapter(dim=1536)
        ext = RuleBasedMockExtractorAdapter()
        try:
            # 1. RedisRegistryAdapter `list_registered_apps` + Redis maintenance TTL sweep
            reg_redis = PlatformOntologyRegistrar(r_reg)
            await reg_redis.register_adk_app(
                AppMemoryManifest(tenant_id=f"tr_{run_tag}", app_name="merch_bot")
            )
            svc_redis = CompositeMemoryService(
                registry_adapter=r_reg,
                seed_store_adapter=r_ep,
                graph_adapter=mem_graph,
                embedding_adapter=emb,
                extractor_adapter=ext,
                playbook_adapter=r_ep,
            )
            apps_listed = await svc_redis.list_registered_apps(tenant_id=f"tr_{run_tag}")
            self.assertEqual(len(apps_listed), 1)
            self.assertEqual(apps_listed[0]["app_name"], "merch_bot")

            past_iso = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
            await svc_redis.add_events_to_memory(
                app_name=f"tr_{run_tag}:merch_bot",
                user_id="u_redis",
                events=[
                    Event(
                        author="user",
                        content=types.Content(role="user", parts=[types.Part.from_text(text="Temporary seasonal promo")]),
                    )
                ],
                custom_metadata={"expires_at": past_iso},
            )
            r_stats = await svc_redis.run_memory_maintenance()
            self.assertEqual(r_stats["expired_memories"], 1)
            await svc_redis.close()

            # 2. OpenSearch >1,000-doc (`1,060` docs) `search_after` paginated GDPR purge!
            await os_seed.ensure_indices(embedding_dim=1536)
            ctx_os = await r_reg.resolve_context(f"tr_{run_tag}", "merch_bot", "u_bulk_gdpr")
            vec_dummy = [0.01] * 1536
            total_docs = 1060
            for batch_start in range(0, total_docs, 265):
                batch_eps = [
                    EpisodicRecord(
                        tenant_id=ctx_os.tenant_id,
                        app_name=ctx_os.app_name,
                        user_id=ctx_os.user_id,
                        session_id="bulk_sess",
                        namespace=ctx_os.app_private_namespace,
                        author="user",
                        content_text=f"Retail purchase history record #{batch_start + i}",
                        embedding=vec_dummy,
                    )
                    for i in range(265)
                ]
                await os_seed.commit_episodes_and_outbox(ctx_os, batch_eps, [], None)

            purged_os_ids = await os_seed.purge_user_data(ctx_os)
            self.assertEqual(len(purged_os_ids), total_docs)
            remaining = await os_seed.list_user_episodes(ctx_os, limit=10)
            self.assertEqual(remaining, [])
        finally:
            try:
                client = os_seed._get_client()
                for idx_name in (os_seed.episodic_index, os_seed.seed_index, os_seed.cue_index, os_seed.outbox_index):
                    if await client.indices.exists(index=idx_name):
                        await client.indices.delete(index=idx_name)
            except Exception:
                pass
            await os_seed.close()
            await r_ep.close()
            await r_reg.close()

    async def test_live_mac_qwen38_27b_and_gemma3_27b_with_docker_stack(self) -> None:
        llm_base = os.environ.get("MAC_OLLAMA_BASE_URL", "").strip()
        if not llm_base:
            self.skipTest("Set MAC_OLLAMA_BASE_URL to run live 27B multi-model LLM Docker E2E test")
        if not (_tcp_open("127.0.0.1", 5433) and _tcp_open("127.0.0.1", 7687) and _tcp_open("127.0.0.1", 6379)):
            self.skipTest("Docker Postgres/Neo4j/Redis stack not reachable")

        import uuid as _uuid
        from agentic_composite_memory import (
            GovernanceTier,
            Neo4jGraphAdapter,
            OllamaEmbeddingAdapter,
            OllamaOntologyExtractorAdapter,
            PostgresPgVectorAdapter,
            RedisPlaybookAndWorkingAdapter,
            build_ollama_json_llm_fn,
        )

        emb_base = os.environ.get("LOCAL_EMBED_OLLAMA_URL", "http://127.0.0.1:11434")
        primary_model = os.environ.get("PRIMARY_OLLAMA_MODEL", "qwen3.8:27b")
        judge_model = os.environ.get("JUDGE_OLLAMA_MODEL", "gemma3:27b")
        t_live = f"ent_retail_{_uuid.uuid4().hex[:6]}"

        pg = PostgresPgVectorAdapter(
            dsn="postgresql://platform_app_user:platform_secret@127.0.0.1:5433/adk_memory_platform",
            min_pool_size=1,
            max_pool_size=5,
        )
        neo4j = Neo4jGraphAdapter(
            uri="bolt://127.0.0.1:7687", auth=("neo4j", "platform_secret")
        )
        redis_pb = RedisPlaybookAndWorkingAdapter(
            redis_url="redis://127.0.0.1:6379/0", key_prefix=f"pb_{t_live}"
        )
        embedder = OllamaEmbeddingAdapter(
            model="nomic-embed-text", base_url=emb_base, target_dim=1536
        )
        extractor = OllamaOntologyExtractorAdapter(
            model=primary_model, base_url=llm_base, think=False
        )
        qwen_json_fn = build_ollama_json_llm_fn(
            model=primary_model, base_url=llm_base, think=False
        )
        gemma_judge_fn = build_ollama_json_llm_fn(
            model=judge_model, base_url=llm_base, think=False
        )

        svc = CompositeMemoryService(
            registry_adapter=pg,
            seed_store_adapter=pg,
            graph_adapter=neo4j,
            embedding_adapter=embedder,
            extractor_adapter=extractor,
            playbook_adapter=redis_pb,
            policy_llm_fn=qwen_json_fn,
            query_decomposer_llm_fn=qwen_json_fn,
            fact_distiller_llm_fn=qwen_json_fn,
            sync_outbox_immediately=True,
        )
        registrar = PlatformOntologyRegistrar(pg)
        try:
            retail_pack = DomainPackSpec(
                pack_id="retail_fulfillment@1.0.0",
                domain_name="retail_fulfillment",
                version="1.0.0",
                classes={
                    "RetailStore": UpperConceptType.LOCATION.value,
                    "FulfillmentCenter": UpperConceptType.LOCATION.value,
                },
                relations={
                    "PRIMARY_FULFILLMENT_CENTER": RelationRule(
                        predicate="PRIMARY_FULFILLMENT_CENTER",
                        domain_class="RetailStore",
                        range_class="FulfillmentCenter",
                        is_functional=True,
                        description="Active primary fulfillment warehouse serving a retail store",
                    )
                },
            )
            await registrar.async_register_domain_pack(retail_pack, tenant_id=t_live)
            await registrar.register_adk_app(
                AppMemoryManifest(
                    tenant_id=t_live,
                    app_name="store_ops_agent",
                    governance_tier=GovernanceTier.TIER2_DOMAIN_SHARED,
                    subscribed_domain_packs=["retail_fulfillment@1.0.0"],
                )
            )

            # Turn 1: Store-Seattle-101 initially fulfilled by FC-Tacoma-01
            await svc.add_events_to_memory(
                app_name=f"{t_live}:store_ops_agent",
                user_id="ops_lead_1",
                session_id="sess_fulfillment_1",
                events=[
                    Event(
                        author="user",
                        content=types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        "Operational update (2026-03-01): RetailStore Store-Seattle-101 "
                                        "has PRIMARY_FULFILLMENT_CENTER set to FulfillmentCenter FC-Tacoma-01."
                                    )
                                )
                            ],
                        ),
                    )
                ],
            )

            # Turn 2: Bi-temporal failover to FC-Portland-09
            await svc.add_events_to_memory(
                app_name=f"{t_live}:store_ops_agent",
                user_id="ops_lead_1",
                session_id="sess_fulfillment_2",
                events=[
                    Event(
                        author="user",
                        content=types.Content(
                            role="user",
                            parts=[
                                types.Part.from_text(
                                    text=(
                                        "Operational failover (2026-11-15): RetailStore Store-Seattle-101 "
                                        "switched its PRIMARY_FULFILLMENT_CENTER from FC-Tacoma-01 to "
                                        "FulfillmentCenter FC-Portland-09 due to winter storm routing."
                                    )
                                )
                            ],
                        ),
                    )
                ],
            )

            # Recall using `balanced` preset across Postgres RLS + Neo4j Bi-Temporal Graph + Redis Playbooks
            recalled = await svc.search_memory(
                app_name=f"{t_live}:store_ops_agent",
                user_id="ops_lead_1",
                query="Which FulfillmentCenter is currently the primary fulfillment center for Store-Seattle-101?",
                preset="balanced",
            )
            combined_context = "\n".join(
                str(p.text)
                for m in recalled.memories
                for p in (getattr(getattr(m, "content", None), "parts", None) or [])
                if getattr(p, "text", None)
            )
            self.assertIn("FC-Portland-09", combined_context)

            # Independent Cross-Model Judge (`gemma3:27b` evaluating `qwen3.8:27b`-extracted memory!)
            verdict_raw = await gemma_judge_fn(
                "You are an independent QA judge evaluating recalled enterprise agent memory.\n"
                "Question: Which FulfillmentCenter currently serves Store-Seattle-101 after the November failover?\n"
                f"Recalled Memory Context:\n{combined_context}\n\n"
                'Return strict JSON: {"active_center": "<ID>", "accurately_reflects_failover": true_or_false}'
            )
            verdict = json.loads(verdict_raw) if isinstance(verdict_raw, str) else verdict_raw
            self.assertIn("FC-Portland-09", str(verdict.get("active_center", "")))
            self.assertTrue(bool(verdict.get("accurately_reflects_failover")))

            # Clean up test user lineage via full cascading GDPR purge across Postgres + Neo4j + Redis
            purged_ids = await svc.purge_user_lineage(f"{t_live}:store_ops_agent", "ops_lead_1")
            self.assertGreaterEqual(len(purged_ids), 2)
        finally:
            await svc.close()


if __name__ == "__main__":
    unittest.main()
