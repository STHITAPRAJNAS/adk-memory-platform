"""
Enterprise API Security (JWT / API-Key / OIDC AuthN + Tenant-Isolated RBAC)
and OpenTelemetry / Prometheus Observability for `agentic-composite-memory`.

Closes the production security & telemetry gap vs. managed cloud services
(Vertex AI Memory Bank / AWS Bedrock AgentCore Memory) while remaining 100%
cloud-agnostic and requiring zero mandatory third-party dependencies.
"""

from __future__ import annotations

import asyncio
import base64
from collections import defaultdict, deque
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import hmac
import json
import logging
import os
import re
import time
from typing import Any, Awaitable, Callable, Iterator, Mapping

import httpx
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

MIN_JWT_SECRET_BYTES = 32

_CURRENT_PRINCIPAL: contextvars.ContextVar["AuthPrincipal | None"] = contextvars.ContextVar(
    "adk_memory_current_principal", default=None
)
_CURRENT_REQUEST_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "adk_memory_current_request_id", default=None
)


def get_current_request_id() -> str | None:
    """Returns the correlation `X-Request-ID` / trace ID bound to the active async request."""
    return _CURRENT_REQUEST_ID.get()


def set_current_request_id(request_id: str | None) -> contextvars.Token[str | None]:
    return _CURRENT_REQUEST_ID.set(request_id)


def reset_current_request_id(token: contextvars.Token[str | None]) -> None:
    _CURRENT_REQUEST_ID.reset(token)


class JsonStructuredLogFormatter(logging.Formatter):
    """Enterprise JSON log formatter injecting `request_id` and `tenant_id` with DLP scrubbing."""

    def format(self, record: logging.LogRecord) -> str:
        from .governance import PIIScrubber

        principal = get_current_principal()
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": PIIScrubber.scrub(record.getMessage()),
            "request_id": get_current_request_id(),
            "tenant_id": principal.tenant_id if principal is not None else None,
            "subject": principal.subject if principal is not None else None,
        }
        if record.exc_info:
            payload["exception"] = PIIScrubber.scrub(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_platform_logging(
    log_format: str | None = None,
    log_level: str | None = None,
) -> None:
    """Configures structured JSON (`MEMORY_LOG_FORMAT=json`) or text logging for enterprise pods."""
    fmt_mode = (log_format or os.getenv("MEMORY_LOG_FORMAT", "text")).strip().lower()
    lvl_name = (log_level or os.getenv("MEMORY_LOG_LEVEL", "INFO")).strip().upper()
    lvl = getattr(logging, lvl_name, logging.INFO)
    pkg_logger = logging.getLogger("agentic_memory_sdk")
    pkg_logger.setLevel(lvl)
    if fmt_mode == "json":
        has_json = any(
            isinstance(getattr(h, "formatter", None), JsonStructuredLogFormatter)
            for h in pkg_logger.handlers
        )
        if not has_json:
            handler = logging.StreamHandler()
            handler.setFormatter(JsonStructuredLogFormatter())
            pkg_logger.handlers = [handler]
            pkg_logger.propagate = False


def get_current_principal() -> "AuthPrincipal | None":
    """Returns the authenticated `AuthPrincipal` bound to the current async request context."""
    return _CURRENT_PRINCIPAL.get()


def set_current_principal(
    principal: "AuthPrincipal | None",
) -> contextvars.Token["AuthPrincipal | None"]:
    """Binds an authenticated `AuthPrincipal` into the current async context."""
    return _CURRENT_PRINCIPAL.set(principal)


def reset_current_principal(token: contextvars.Token["AuthPrincipal | None"]) -> None:
    """Restores the previous `AuthPrincipal` context after request completion."""
    _CURRENT_PRINCIPAL.reset(token)


class MemoryRole(str, Enum):
    """Role-Based Access Control (RBAC) roles for the Memory Platform API & MCP."""

    READER = "reader"  # Can search memory, check_answerable, read working blocks & revisions
    AGENT = "agent"  # READER + commit episodes, edit working blocks, record traces/playbooks
    ONTOLOGY_STEWARD = "ontology_steward"  # Can register/review/induce/certify/evolve ontologies
    COMPLIANCE_ADMIN = "compliance_admin"  # Can run GDPR purge, manual edit/delete, maintenance
    PLATFORM_ADMIN = "platform_admin"  # Full superuser access across tenant


ROLE_HIERARCHY: dict[MemoryRole, set[MemoryRole]] = {
    MemoryRole.READER: {MemoryRole.READER},
    MemoryRole.AGENT: {MemoryRole.READER, MemoryRole.AGENT},
    MemoryRole.ONTOLOGY_STEWARD: {MemoryRole.READER, MemoryRole.ONTOLOGY_STEWARD},
    MemoryRole.COMPLIANCE_ADMIN: {MemoryRole.READER, MemoryRole.COMPLIANCE_ADMIN},
    MemoryRole.PLATFORM_ADMIN: {
        MemoryRole.READER,
        MemoryRole.AGENT,
        MemoryRole.ONTOLOGY_STEWARD,
        MemoryRole.COMPLIANCE_ADMIN,
        MemoryRole.PLATFORM_ADMIN,
    },
}


class AuthPrincipal(BaseModel):
    """Authenticated caller identity resolved from a JWT, API Key, or custom OIDC verifier."""

    subject: str
    tenant_id: str
    roles: list[MemoryRole] = Field(default_factory=lambda: [MemoryRole.AGENT])
    allowed_apps: list[str] | None = Field(
        default=None,
        description="Optional allowlist of app_names this principal may access (None = all apps in tenant)",
    )
    allowed_users: list[str] | None = Field(
        default=None,
        description="Optional allowlist of user_ids this principal may access (None = all users in tenant)",
    )

    def has_role(self, required: MemoryRole) -> bool:
        effective: set[MemoryRole] = set()
        for r in self.roles:
            effective.update(ROLE_HIERARCHY.get(r, {r}))
        return required in effective


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def mint_hs256_jwt(
    payload: dict[str, Any],
    secret: str,
    expires_in_seconds: int = 3600,
) -> str:
    """Mints a standard RFC 7519 HS256 JWT using Python stdlib (zero external crypto deps)."""
    header = {"alg": "HS256", "typ": "JWT"}
    body = dict(payload)
    now = int(time.time())
    body.setdefault("iat", now)
    body.setdefault("exp", now + expires_in_seconds)
    h_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url_encode(json.dumps(body, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h_b64}.{p_b64}.{_b64url_encode(sig)}"


def verify_hs256_jwt(
    token: str,
    secret: str,
    expected_issuer: str | None = None,
    expected_audience: str | None = None,
    leeway_sec: int = 30,
) -> dict[str, Any]:
    """Verifies an HS256 JWT signature, expiration, not-before (`nbf`), issuer, and audience."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT: expected 3 segments")
    h_b64, p_b64, s_b64 = parts
    header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
    if not isinstance(header, dict) or header.get("alg") != "HS256":
        alg = header.get("alg") if isinstance(header, dict) else type(header).__name__
        raise ValueError(f"Unsupported JWT alg: {alg}")
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    expected_sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    actual_sig = _b64url_decode(s_b64)
    if not hmac.compare_digest(expected_sig, actual_sig):
        raise ValueError("Invalid JWT signature")
    payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Malformed JWT payload: expected JSON object")
    _validate_registered_jwt_claims(
        payload,
        expected_issuer=expected_issuer,
        expected_audience=expected_audience,
        leeway_sec=leeway_sec,
    )
    return payload


def _validate_registered_jwt_claims(
    payload: dict[str, Any],
    *,
    expected_issuer: str | None = None,
    expected_audience: str | None = None,
    leeway_sec: int = 30,
) -> None:
    now = int(time.time())
    if "exp" not in payload or payload["exp"] is None or isinstance(payload["exp"], bool):
        raise ValueError("JWT missing required numeric 'exp' claim")
    try:
        exp_val = int(payload["exp"])
    except (TypeError, ValueError) as exc:
        raise ValueError("JWT 'exp' claim must be numeric") from exc
    if exp_val + int(leeway_sec) <= now:
        raise ValueError("JWT has expired")
    if "nbf" in payload and payload["nbf"] is not None:
        if isinstance(payload["nbf"], bool):
            raise ValueError("JWT 'nbf' claim must be numeric")
        try:
            nbf_val = int(payload["nbf"])
        except (TypeError, ValueError) as exc:
            raise ValueError("JWT 'nbf' claim must be numeric") from exc
        if nbf_val - int(leeway_sec) > now:
            raise ValueError("JWT is not yet valid ('nbf' in the future)")
    if expected_issuer and payload.get("iss") != expected_issuer:
        raise ValueError("JWT issuer mismatch")
    if expected_audience:
        aud = payload.get("aud")
        if isinstance(aud, list):
            if expected_audience not in aud:
                raise ValueError("JWT audience mismatch")
        elif aud != expected_audience:
            raise ValueError("JWT audience mismatch")


_RSA_PKCS1_DIGEST_INFO: dict[str, tuple[Any, bytes]] = {
    "RS256": (
        hashlib.sha256,
        bytes.fromhex("3031300d060960864801650304020105000420"),
    ),
    "RS384": (
        hashlib.sha384,
        bytes.fromhex("3041300d060960864801650304020205000430"),
    ),
    "RS512": (
        hashlib.sha512,
        bytes.fromhex("3051300d060960864801650304020305000440"),
    ),
}


def verify_jwk_asymmetric_signature(
    alg: str,
    signing_input: bytes,
    signature: bytes,
    jwk: Mapping[str, Any],
) -> None:
    """
    Verifies an asymmetric RFC 7517 JWK signature:
      - `RS256` / `RS384` / `RS512` via strict RFC 8017 `RSASSA-PKCS1-v1_5`
        (pure Python `pow(s, e, n)` with exact EM length & DER `DigestInfo` comparison — zero external C deps required!).
      - `ES256` (ECDSA P-256) when `cryptography` is installed.
    """
    if alg in _RSA_PKCS1_DIGEST_INFO:
        if jwk.get("kty") != "RSA" or "n" not in jwk or "e" not in jwk:
            raise ValueError("JWK is not a valid RSA public key")
        n_bytes = _b64url_decode(str(jwk["n"]))
        e_bytes = _b64url_decode(str(jwk["e"]))
        k_len = len(n_bytes)
        if k_len < 256:
            raise ValueError(f"RSA key modulus too short ({k_len * 8} bits < 2048 bits)")
        if len(signature) != k_len:
            raise ValueError("Invalid RSA signature byte length")
        n_int = int.from_bytes(n_bytes, "big")
        e_int = int.from_bytes(e_bytes, "big")
        s_int = int.from_bytes(signature, "big")
        if s_int <= 1 or s_int >= (n_int - 1) or e_int < 3 or (e_int % 2 == 0):
            raise ValueError("Invalid RSA signature or public exponent value")
        m_int = pow(s_int, e_int, n_int)
        em = m_int.to_bytes(k_len, "big")
        hash_fn, der_prefix = _RSA_PKCS1_DIGEST_INFO[alg]
        t_bytes = der_prefix + hash_fn(signing_input).digest()
        ps_len = k_len - len(t_bytes) - 3
        if ps_len < 8:
            raise ValueError("RSA modulus too short for PKCS#1 v1.5 padding")
        expected_em = b"\x00\x01" + (b"\xff" * ps_len) + b"\x00" + t_bytes
        if not hmac.compare_digest(em, expected_em):
            raise ValueError("Invalid RSA JWK signature")
        return

    if alg == "ES256":
        if jwk.get("kty") != "EC" or jwk.get("crv") != "P-256":
            raise ValueError("ES256 requires an EC P-256 JWK")
        if len(signature) != 64:
            raise ValueError("Invalid ES256 raw R||S signature length")
        try:
            from cryptography.hazmat.primitives import hashes
            from cryptography.hazmat.primitives.asymmetric import ec, utils as _asym_utils
        except ImportError as exc:
            raise ValueError(
                "ES256 JWT verification requires 'cryptography'. Install cryptography or use RS256."
            ) from exc
        x_int = int.from_bytes(_b64url_decode(str(jwk["x"])), "big")
        y_int = int.from_bytes(_b64url_decode(str(jwk["y"])), "big")
        pub_key = ec.EllipticCurvePublicNumbers(
            x_int, y_int, ec.SECP256R1()
        ).public_key()
        r_int = int.from_bytes(signature[:32], "big")
        s_int = int.from_bytes(signature[32:], "big")
        der_sig = _asym_utils.encode_dss_signature(r_int, s_int)
        try:
            pub_key.verify(der_sig, signing_input, ec.ECDSA(hashes.SHA256()))
        except Exception as exc:
            raise ValueError("Invalid ES256 JWK signature") from exc
        return

    raise ValueError(f"Unsupported OIDC JWT algorithm: {alg}")


class JwksOidcTokenVerifier:
    """
    Enterprise OIDC / JWKS (`RS256`, `RS384`, `RS512`, `ES256`) Bearer JWT Verifier
    compatible with Okta, Microsoft Entra ID, Auth0, Keycloak, Google Cloud IAM, and AWS Cognito.

    Features:
      - Automatic OIDC discovery (`{issuer}/.well-known/openid-configuration` -> `jwks_uri`) or explicit `jwks_url` / `static_jwks`.
      - Concurrency-safe TTL key caching (`cache_ttl_sec`) with single-flight `kid`-miss refresh for zero-downtime key rotation.
      - Strict `exp`, `nbf`, `iss`, `aud`, and `jti` revocation enforcement.
      - Configurable `tenant_claim` and `roles_claim` mapping into `AuthPrincipal`.
    """

    def __init__(
        self,
        *,
        jwks_url: str | None = None,
        issuer: str | None = None,
        audience: str | None = None,
        static_jwks: Mapping[str, Any] | None = None,
        cache_ttl_sec: float = 300.0,
        min_force_refresh_interval_sec: float = 30.0,
        allow_insecure_http: bool = False,
        leeway_sec: int = 30,
        tenant_claim: str = "tenant_id",
        roles_claim: str = "roles",
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        if not jwks_url and not issuer and not static_jwks:
            raise ValueError(
                "JwksOidcTokenVerifier requires at least one of `jwks_url`, `issuer`, or `static_jwks`."
            )
        if not allow_insecure_http and http_client is None:
            for label, url_val in (("jwks_url", jwks_url), ("issuer", issuer)):
                if url_val and url_val.lower().startswith("http://"):
                    raise ValueError(
                        f"JwksOidcTokenVerifier `{label}` must use 'https://' in production "
                        "(pass `allow_insecure_http=True` or `MEMORY_OIDC_ALLOW_INSECURE_HTTP=true` for local HTTP testing)."
                    )
        self.jwks_url = jwks_url
        self.issuer = issuer
        self.audience = audience
        self.cache_ttl_sec = max(10.0, float(cache_ttl_sec))
        self.min_force_refresh_interval_sec = max(0.0, float(min_force_refresh_interval_sec))
        self.allow_insecure_http = allow_insecure_http
        self.leeway_sec = max(0, int(leeway_sec))
        self.tenant_claim = tenant_claim
        self.roles_claim = roles_claim
        self._http_client = http_client
        self._keys_by_kid: dict[str, dict[str, Any]] = {}
        self._unnamed_keys: list[dict[str, Any]] = []
        self._cache_expires_at: float = 0.0
        self._last_force_refresh_at: float = 0.0
        self._lock = asyncio.Lock()
        if static_jwks is not None:
            self._load_jwks_payload(static_jwks)
            self._cache_expires_at = float("inf")

    def _load_jwks_payload(self, payload: Mapping[str, Any]) -> None:
        keys = payload.get("keys")
        if not isinstance(keys, list):
            raise ValueError("Invalid JWKS document: missing 'keys' array")
        by_kid: dict[str, dict[str, Any]] = {}
        unnamed: list[dict[str, Any]] = []
        for entry in keys:
            if not isinstance(entry, dict):
                continue
            use = entry.get("use")
            if use and use != "sig":
                continue
            kid = entry.get("kid")
            if isinstance(kid, str) and kid.strip():
                by_kid[kid.strip()] = dict(entry)
            else:
                unnamed.append(dict(entry))
        self._keys_by_kid = by_kid
        self._unnamed_keys = unnamed

    async def _refresh_jwks(self, *, force: bool = False) -> None:
        now = time.monotonic()
        has_keys = bool(self._keys_by_kid or self._unnamed_keys)
        if not force and now < self._cache_expires_at and has_keys:
            return
        if (
            force
            and has_keys
            and self._last_force_refresh_at > 0.0
            and (now - self._last_force_refresh_at) < self.min_force_refresh_interval_sec
        ):
            return
        async with self._lock:
            now = time.monotonic()
            has_keys = bool(self._keys_by_kid or self._unnamed_keys)
            if not force and now < self._cache_expires_at and has_keys:
                return
            if (
                force
                and has_keys
                and self._last_force_refresh_at > 0.0
                and (now - self._last_force_refresh_at) < self.min_force_refresh_interval_sec
            ):
                return
            if self._cache_expires_at == float("inf") and not self.jwks_url and not self.issuer:
                return

            async def _fetch(client: httpx.AsyncClient) -> None:
                target_url = self.jwks_url
                if not target_url and self.issuer:
                    disc_url = self.issuer.rstrip("/") + "/.well-known/openid-configuration"
                    disc_resp = await client.get(disc_url)
                    disc_resp.raise_for_status()
                    disc_json = disc_resp.json()
                    target_url = str(disc_json.get("jwks_uri") or "").strip()
                    if not target_url:
                        raise ValueError("OIDC discovery document missing 'jwks_uri'")
                    if (
                        not self.allow_insecure_http
                        and self._http_client is None
                        and target_url.lower().startswith("http://")
                    ):
                        raise ValueError("Discovered OIDC 'jwks_uri' must use 'https://'")
                    self.jwks_url = target_url
                if not target_url:
                    raise ValueError("No JWKS URL configured for OIDC verification")
                jwks_resp = await client.get(target_url)
                jwks_resp.raise_for_status()
                self._load_jwks_payload(jwks_resp.json())
                done_ts = time.monotonic()
                self._cache_expires_at = done_ts + self.cache_ttl_sec
                if force:
                    self._last_force_refresh_at = done_ts

            if self._http_client is not None:
                await _fetch(self._http_client)
            else:
                async with httpx.AsyncClient(timeout=10.0) as client:
                    await _fetch(client)

    async def verify_claims(self, token: str) -> dict[str, Any]:
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("Malformed JWT: expected 3 segments")
        h_b64, p_b64, s_b64 = parts
        header = json.loads(_b64url_decode(h_b64).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("Malformed JWT header")
        alg = str(header.get("alg") or "")
        if alg not in ("RS256", "RS384", "RS512", "ES256"):
            raise ValueError(f"Unsupported OIDC JWT alg: {alg}")

        await self._refresh_jwks(force=False)
        kid = header.get("kid")
        candidate_keys: list[dict[str, Any]] = []
        if isinstance(kid, str) and kid.strip():
            k_obj = self._keys_by_kid.get(kid.strip())
            if k_obj is None and (self.jwks_url or self.issuer):
                await self._refresh_jwks(force=True)
                k_obj = self._keys_by_kid.get(kid.strip())
            if k_obj is None:
                raise ValueError(f"Unknown JWK kid: {kid}")
            candidate_keys = [k_obj]
        else:
            candidate_keys = [*self._keys_by_kid.values(), *self._unnamed_keys]
        if not candidate_keys:
            raise ValueError("No matching JWK public keys available")

        signing_input = f"{h_b64}.{p_b64}".encode("ascii")
        sig_bytes = _b64url_decode(s_b64)
        verified = False
        last_err: Exception | None = None
        for jwk in candidate_keys:
            try:
                verify_jwk_asymmetric_signature(alg, signing_input, sig_bytes, jwk)
                verified = True
                break
            except Exception as exc:
                last_err = exc
        if not verified:
            raise ValueError(f"OIDC JWK signature verification failed: {last_err}")

        payload = json.loads(_b64url_decode(p_b64).decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Malformed JWT payload")
        _validate_registered_jwt_claims(
            payload,
            expected_issuer=self.issuer,
            expected_audience=self.audience,
            leeway_sec=self.leeway_sec,
        )
        return payload

    async def __call__(self, token: str) -> AuthPrincipal:
        claims = await self.verify_claims(token)
        raw_tenant = claims.get(self.tenant_claim) or claims.get("tenant_id")
        if not raw_tenant or not isinstance(raw_tenant, str) or not raw_tenant.strip():
            raise PermissionError(
                f"OIDC JWT missing required non-empty '{self.tenant_claim}' claim"
            )
        raw_roles = claims.get(self.roles_claim, claims.get("roles", [MemoryRole.AGENT.value]))
        if isinstance(raw_roles, str):
            raw_roles = [r.strip() for r in raw_roles.split() if r.strip()]
        valid_role_vals = {m.value for m in MemoryRole}
        parsed_roles = (
            [MemoryRole(r) for r in raw_roles if r in valid_role_vals]
            if isinstance(raw_roles, list)
            else []
        )
        return AuthPrincipal(
            subject=str(claims.get("sub", "oidc_user")),
            tenant_id=raw_tenant.strip(),
            roles=parsed_roles or [MemoryRole.AGENT],
            allowed_apps=claims.get("allowed_apps"),
            allowed_users=claims.get("allowed_users"),
        )

    async def verify_token(
        self, token: str, *, revoked_jtis: set[str] | None = None
    ) -> AuthPrincipal:
        """`TokenVerifierAdapter` protocol entry point verifying OIDC claims + `revoked_jtis`."""
        claims = await self.verify_claims(token)
        if revoked_jtis and str(claims.get("jti") or "") in revoked_jtis:
            raise ValueError("OIDC Bearer JWT has been revoked ('jti' denylisted)")
        raw_tenant = claims.get(self.tenant_claim)
        if not raw_tenant or not isinstance(raw_tenant, str) or not raw_tenant.strip():
            raise ValueError(
                f"OIDC JWT missing required non-empty '{self.tenant_claim}' claim"
            )
        raw_roles = claims.get(self.roles_claim, claims.get("roles", [MemoryRole.AGENT.value]))
        if isinstance(raw_roles, str):
            raw_roles = [r.strip() for r in raw_roles.split() if r.strip()]
        valid_role_vals = {m.value for m in MemoryRole}
        parsed_roles = (
            [MemoryRole(r) for r in raw_roles if r in valid_role_vals]
            if isinstance(raw_roles, list)
            else []
        )
        return AuthPrincipal(
            subject=str(claims.get("sub", "oidc_user")),
            tenant_id=raw_tenant.strip(),
            roles=parsed_roles or [MemoryRole.AGENT],
            allowed_apps=claims.get("allowed_apps"),
            allowed_users=claims.get("allowed_users"),
        )


def hash_api_key(raw_key: str) -> str:
    """Returns a `sha256:<hex>` digest suitable for storing hashed API keys in `MEMORY_API_KEYS_JSON`."""
    return "sha256:" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


@dataclass
class AuthPolicyConfig:
    """
    Production API AuthN/AuthZ policy for FastAPI & MCP endpoints.
    Disabled by default (`enabled=False`) so local development works with zero config.
    """

    enabled: bool = False
    api_keys: dict[str, AuthPrincipal] = field(default_factory=dict)
    jwt_secret: str | None = None
    jwt_issuer: str | None = None
    jwt_audience: str | None = None
    enforce_tenant_isolation: bool = True
    api_rate_limit_rpm: int | None = None
    rate_limit_fail_closed: bool = False
    public_paths: tuple[str, ...] = ("/health", "/healthz", "/readyz", "/docs", "/openapi.json", "/redoc", "/ui")
    oidc_verifier: JwksOidcTokenVerifier | None = None
    revoked_jtis: set[str] = field(default_factory=set)
    redis_client: Any = None
    redis_client_getter: Callable[[], Awaitable[Any]] | None = None
    custom_token_verifier: Callable[..., Awaitable[AuthPrincipal | None]] | None = None
    custom_request_authenticator: Callable[[Mapping[str, str]], Awaitable[AuthPrincipal | None]] | None = None

    def __post_init__(self) -> None:
        if self.enabled and self.jwt_secret is not None:
            if len(self.jwt_secret.encode("utf-8")) < MIN_JWT_SECRET_BYTES:
                raise ValueError(
                    f"JWT secret must be at least {MIN_JWT_SECRET_BYTES} bytes long "
                    f"(got {len(self.jwt_secret.encode('utf-8'))} bytes)"
                )

    def revoke_jti(self, jti: str) -> None:
        """Revokes a JWT token ID (`jti`) immediately in local memory across HS256 & OIDC verifiers."""
        if jti and jti.strip():
            self.revoked_jtis.add(jti.strip())

    async def async_revoke_jti(self, jti: str, ttl_sec: int = 86400) -> None:
        """Revokes a JWT token ID (`jti`) both in local memory and in Redis (when configured) across pods."""
        clean_jti = (jti or "").strip()
        if not clean_jti:
            return
        self.revoked_jtis.add(clean_jti)
        r_cli = self.redis_client
        if r_cli is None and self.redis_client_getter is not None:
            try:
                r_cli = await self.redis_client_getter()
            except Exception:
                r_cli = None
        if r_cli is not None:
            await r_cli.setex(f"adk_mem:revoked_jti:{clean_jti}", max(60, int(ttl_sec)), "1")

    async def _is_jti_revoked(self, jti: str) -> bool:
        if not jti:
            return False
        if jti in self.revoked_jtis:
            return True
        r_cli = self.redis_client
        if r_cli is None and self.redis_client_getter is not None:
            try:
                r_cli = await self.redis_client_getter()
            except Exception:
                r_cli = None
        if r_cli is not None:
            try:
                return bool(await r_cli.exists(f"adk_mem:revoked_jti:{jti}"))
            except Exception:
                return False
        return False

    def _match_api_key_constant_time(self, candidate_token: str) -> AuthPrincipal | None:
        """
        Matches an incoming API key against `self.api_keys` (supporting both plaintext keys
        and pre-hashed `'sha256:<64-hex>'` entries) using constant-time SHA-256 digest comparison.
        """
        if not self.api_keys:
            return None
        cand_hex = hashlib.sha256(candidate_token.encode("utf-8")).hexdigest()
        matched: AuthPrincipal | None = None
        for stored_key, principal in self.api_keys.items():
            if stored_key.startswith("sha256:") and len(stored_key) == 71:
                expected_hex = stored_key[7:].lower()
            else:
                expected_hex = hashlib.sha256(stored_key.encode("utf-8")).hexdigest()
            if hmac.compare_digest(cand_hex, expected_hex):
                matched = principal
        return matched

    async def authenticate(
        self,
        authorization_header: str | None,
        api_key_header: str | None,
        headers: Mapping[str, str] | None = None,
    ) -> AuthPrincipal:
        """
        Resolves an `AuthPrincipal` via Bring-Your-Own-Auth hooks or built-in adapters:
          1. `custom_request_authenticator(headers)` — for API Gateways, Istio/Envoy mTLS, Kong, Apigee, Cloud IAP.
          2. Static `api_keys` registry (`X-API-Key` or `Authorization: Bearer`).
          3. `custom_token_verifier(token)` — for Okta, Entra ID, Auth0, Cognito OIDC/JWKS tokens.
          4. Built-in HS256 JWT verification (`jwt_secret` >= 32 bytes).
        """
        # 0. Bring-Your-Own-Auth request-header authenticator (e.g. Istio mTLS / Kong / Cloud IAP)
        if self.custom_request_authenticator is not None and headers is not None:
            principal = await self.custom_request_authenticator(headers)
            if principal is not None:
                return principal

        token: str | None = None
        if api_key_header:
            token = api_key_header.strip()
        elif authorization_header and authorization_header.lower().startswith("bearer "):
            token = authorization_header[7:].strip()

        if not token:
            raise PermissionError("Missing authentication credentials (X-API-Key or Bearer token)")

        # Check revoked `jti` (in-memory + optional multi-pod Redis denylist) before accepting any JWT path
        if token.count(".") == 2 and (
            self.revoked_jtis or self.redis_client is not None or self.redis_client_getter is not None
        ):
            try:
                _p = json.loads(_b64url_decode(token.split(".")[1]).decode("utf-8"))
                cand_jti = str(_p.get("jti") or "") if isinstance(_p, dict) else ""
                if cand_jti and await self._is_jti_revoked(cand_jti):
                    raise PermissionError("Bearer JWT has been revoked ('jti' denylisted)")
            except PermissionError:
                raise
            except Exception:
                pass

        # 1. Constant-time SHA-256 API Key lookup (supports `sha256:<hex>` hashed keys!)
        api_key_principal = self._match_api_key_constant_time(token)
        if api_key_principal is not None:
            return api_key_principal

        # 2. Built-in OIDC / JWKS (`RS256` / `ES256`) verifier
        if self.oidc_verifier is not None and token.count(".") == 2:
            try:
                return await self.oidc_verifier.verify_token(
                    token, revoked_jtis=self.revoked_jtis
                )
            except Exception as exc:
                if not self.jwt_secret and self.custom_token_verifier is None:
                    raise PermissionError(f"Invalid OIDC Bearer JWT: {exc}") from exc

        # 3. Custom async OIDC / JWKS / Entra / Okta verifier
        if self.custom_token_verifier is not None:
            import inspect as _inspect

            try:
                params = _inspect.signature(self.custom_token_verifier).parameters
                accepts_revoked = "revoked_jtis" in params or any(
                    p.kind == _inspect.Parameter.VAR_KEYWORD for p in params.values()
                )
            except (TypeError, ValueError):
                accepts_revoked = False
            principal = (
                await self.custom_token_verifier(token, revoked_jtis=self.revoked_jtis)
                if accepts_revoked
                else await self.custom_token_verifier(token)
            )
            if principal is not None:
                return principal

        # 4. Built-in HS256 JWT verification
        if self.jwt_secret:
            try:
                claims = verify_hs256_jwt(
                    token,
                    self.jwt_secret,
                    expected_issuer=self.jwt_issuer,
                    expected_audience=self.jwt_audience,
                )
            except Exception as exc:
                raise PermissionError(f"Invalid Bearer JWT: {exc}") from exc
            raw_tenant = claims.get("tenant_id")
            if not raw_tenant or not isinstance(raw_tenant, str) or not raw_tenant.strip():
                raise PermissionError("JWT missing required non-empty 'tenant_id' claim")
            raw_roles = claims.get("roles", [MemoryRole.AGENT.value])
            if isinstance(raw_roles, str):
                raw_roles = [raw_roles]
            parsed_roles = [MemoryRole(r) for r in raw_roles if r in {m.value for m in MemoryRole}]
            return AuthPrincipal(
                subject=str(claims.get("sub", "jwt_user")),
                tenant_id=raw_tenant.strip(),
                roles=parsed_roles or [MemoryRole.AGENT],
                allowed_apps=claims.get("allowed_apps"),
                allowed_users=claims.get("allowed_users"),
            )

        raise PermissionError("Invalid API key or unrecognized Bearer token")

    @classmethod
    def from_env(cls) -> "AuthPolicyConfig":
        """
        Loads `AuthPolicyConfig` from environment variables for `adk-memory serve-api`:
          - `MEMORY_AUTH_ENABLED` (`true`/`false`; auto-enabled if JWT secret or API keys are set)
          - `MEMORY_JWT_SECRET`, `MEMORY_JWT_ISSUER`, `MEMORY_JWT_AUDIENCE`
          - `MEMORY_ADMIN_API_KEY` (grants PLATFORM_ADMIN across tenant `*` or `MEMORY_ADMIN_TENANT_ID`)
          - `MEMORY_AGENT_API_KEY` (grants AGENT on `MEMORY_AGENT_TENANT_ID`, default `t1`)
          - `MEMORY_API_KEYS_JSON` (JSON map of `{key: {subject, tenant_id, roles, allowed_apps?, allowed_users?}}`)
        """
        import os

        jwt_secret = os.getenv("MEMORY_JWT_SECRET") or None
        jwt_issuer = os.getenv("MEMORY_JWT_ISSUER") or None
        jwt_audience = os.getenv("MEMORY_JWT_AUDIENCE") or None
        api_keys: dict[str, AuthPrincipal] = {}

        admin_key = os.getenv("MEMORY_ADMIN_API_KEY")
        if admin_key:
            api_keys[admin_key] = AuthPrincipal(
                subject="env_platform_admin",
                tenant_id=os.getenv("MEMORY_ADMIN_TENANT_ID", "*"),
                roles=[MemoryRole.PLATFORM_ADMIN],
            )
        agent_key = os.getenv("MEMORY_AGENT_API_KEY")
        if agent_key:
            api_keys[agent_key] = AuthPrincipal(
                subject="env_agent",
                tenant_id=os.getenv("MEMORY_AGENT_TENANT_ID", "t1"),
                roles=[MemoryRole.AGENT],
            )
        raw_keys_json = os.getenv("MEMORY_API_KEYS_JSON")
        if raw_keys_json:
            parsed = json.loads(raw_keys_json)
            if isinstance(parsed, dict):
                for k, v in parsed.items():
                    api_keys[str(k)] = AuthPrincipal.model_validate(v)

        oidc_jwks_url = os.getenv("MEMORY_OIDC_JWKS_URL") or None
        oidc_issuer = os.getenv("MEMORY_OIDC_ISSUER") or None
        oidc_audience = os.getenv("MEMORY_OIDC_AUDIENCE") or jwt_audience
        oidc_static_raw = os.getenv("MEMORY_OIDC_STATIC_JWKS_JSON") or None
        oidc_verifier: JwksOidcTokenVerifier | None = None
        if oidc_jwks_url or oidc_issuer or oidc_static_raw:
            static_jwks = json.loads(oidc_static_raw) if oidc_static_raw else None
            allow_http = (
                os.getenv("MEMORY_OIDC_ALLOW_INSECURE_HTTP", "false").strip().lower()
                in ("1", "true", "yes")
            )
            oidc_verifier = JwksOidcTokenVerifier(
                jwks_url=oidc_jwks_url,
                issuer=oidc_issuer,
                audience=oidc_audience,
                static_jwks=static_jwks,
                allow_insecure_http=allow_http,
                tenant_claim=os.getenv("MEMORY_OIDC_TENANT_CLAIM", "tenant_id"),
                roles_claim=os.getenv("MEMORY_OIDC_ROLES_CLAIM", "roles"),
            )

        revoked_raw = os.getenv("MEMORY_REVOKED_JTIS") or ""
        revoked_jtis = {j.strip() for j in revoked_raw.split(",") if j.strip()}

        custom_verifier_name = (os.getenv("MEMORY_AUTH_VERIFIER") or "").strip()
        custom_req_auth_name = (os.getenv("MEMORY_REQUEST_AUTHENTICATOR") or "").strip()
        custom_token_verifier = None
        custom_request_authenticator = None
        if custom_verifier_name:
            from .adapter_registry import ADAPTER_REGISTRY

            custom_token_verifier = ADAPTER_REGISTRY.create_auth_verifier(
                custom_verifier_name, os.environ
            )
        if custom_req_auth_name:
            from .adapter_registry import ADAPTER_REGISTRY

            custom_request_authenticator = ADAPTER_REGISTRY.create_request_authenticator(
                custom_req_auth_name, os.environ
            )

        raw_enabled = os.getenv("MEMORY_AUTH_ENABLED")
        if raw_enabled is not None:
            enabled = raw_enabled.strip().lower() in ("1", "true", "yes")
        else:
            enabled = bool(
                jwt_secret
                or api_keys
                or oidc_verifier is not None
                or custom_token_verifier is not None
                or custom_request_authenticator is not None
            )

        raw_fail_closed = os.getenv("MEMORY_RATE_LIMIT_FAIL_CLOSED")
        rate_limit_fail_closed = (
            raw_fail_closed.strip().lower() in ("1", "true", "yes")
            if raw_fail_closed is not None
            else False
        )
        raw_rpm = os.getenv("MEMORY_API_RATE_LIMIT_RPM")
        api_rate_limit_rpm: int | None = None
        if raw_rpm is not None and raw_rpm.strip():
            try:
                parsed_rpm = int(raw_rpm.strip())
            except ValueError as exc:
                raise ValueError(
                    f"MEMORY_API_RATE_LIMIT_RPM must be a positive integer, got {raw_rpm!r}"
                ) from exc
            if parsed_rpm <= 0:
                raise ValueError(
                    f"MEMORY_API_RATE_LIMIT_RPM must be > 0, got {parsed_rpm}"
                )
            api_rate_limit_rpm = parsed_rpm

        return cls(
            enabled=enabled,
            api_keys=api_keys,
            jwt_secret=jwt_secret,
            jwt_issuer=jwt_issuer,
            jwt_audience=jwt_audience,
            api_rate_limit_rpm=api_rate_limit_rpm,
            rate_limit_fail_closed=rate_limit_fail_closed,
            oidc_verifier=oidc_verifier,
            revoked_jtis=revoked_jtis,
            custom_token_verifier=custom_token_verifier,
            custom_request_authenticator=custom_request_authenticator,
        )

    @staticmethod
    def is_global_admin_route(path: str) -> bool:
        """Routes that operate across ALL tenants require a global PLATFORM_ADMIN (`tenant_id == '*'`)."""
        p = path.lower().rstrip("/")
        return (
            p.endswith("/v1/maintenance/run")
            or p.endswith("/v1/outbox/flush")
            or p.endswith("/v1/outbox/status")
            or p.endswith("/v1/outbox/replay-dlq")
        )

    @staticmethod
    def is_global_admin_mcp_tool(tool_name: str) -> bool:
        return tool_name.strip().lower() == "run_memory_maintenance"

    @staticmethod
    def required_role_for_mcp_tool(tool_name: str) -> MemoryRole:
        """Maps every MCP tool name to its minimum required RBAC role."""
        name = tool_name.strip().lower()
        if name == "run_memory_maintenance":
            return MemoryRole.PLATFORM_ADMIN
        if name == "purge_user_lineage":
            return MemoryRole.COMPLIANCE_ADMIN
        if name in (
            "register_domain_pack",
            "induce_domain_pack",
            "certify_domain_pack",
            "register_app_manifest",
            "evolve_app_ontology",
            "invalidate_graph_fact",
        ):
            return MemoryRole.ONTOLOGY_STEWARD
        if name in (
            "commit_episode",
            "ingest_memory",
            "ingest_document",
            "record_decision_trace",
            "register_playbook",
            "edit_working_memory_block",
            "trigger_auto_dream",
        ):
            return MemoryRole.AGENT
        if name in (
            "recall_context",
            "check_answerable",
            "inspect_platform_governance",
            "list_user_memories",
            "get_memory_revisions",
            "inspect_background_tasks",
            "inspect_graph_facts",
            "inspect_ontology_overflow",
            "hydrate_agent_prompt",
            "classify_intent_and_cache",
            "search_memory_tools",
            "execute_memory_tool",
        ):
            return MemoryRole.READER
        # Default-deny safe fallback for any unknown tool
        return MemoryRole.PLATFORM_ADMIN

    @staticmethod
    def required_role_for_route(method: str, path: str) -> MemoryRole:
        """Maps actual FastAPI HTTP routes to minimum required RBAC role."""
        m = method.upper()
        p = path.lower().rstrip("/")
        # Global cross-tenant operations require PLATFORM_ADMIN (with tenant_id == '*')
        if (
            p.endswith("/v1/maintenance/run")
            or p.endswith("/v1/outbox/flush")
            or p.endswith("/v1/outbox/status")
            or p.endswith("/v1/outbox/replay-dlq")
        ):
            return MemoryRole.PLATFORM_ADMIN
        # Compliance & destructive lifecycle routes
        if p.endswith("/v1/lineage/purge") or p.endswith("/v1/memory/purge"):
            return MemoryRole.COMPLIANCE_ADMIN
        if "/v1/memory/items" in p and m in ("PUT", "PATCH", "DELETE"):
            return MemoryRole.COMPLIANCE_ADMIN
        # Human-in-the-Loop Graph & Playbook Curation routes
        if p.endswith("/v1/graph/facts/invalidate"):
            return MemoryRole.ONTOLOGY_STEWARD
        if p.startswith("/v1/playbooks/") and m == "DELETE":
            return MemoryRole.ONTOLOGY_STEWARD
        # Ontology & App Control Plane routes
        if any(
            seg in p
            for seg in (
                "/v1/domains/",
                "/v1/ontology/",
                "/v1/apps/register",
                "/v1/apps/onboard",
            )
        ):
            return MemoryRole.READER if m == "GET" else MemoryRole.ONTOLOGY_STEWARD
        # MCP transport endpoints: READER may list tools/resources/prompts & invoke read-only tools;
        # mutating MCP tools escalate via `required_role_for_mcp_tool` in middleware & tool handlers.
        if p.startswith("/mcp/http") or p.startswith("/mcp/sse") or p == "/v1/mcp/call":
            return MemoryRole.READER
        # Explicitly read-only POST query routes
        if (
            p.endswith("/v1/memory/search")
            or p.endswith("/v1/memory/check-answerable")
            or p.endswith("/v1/memory/prompt")
            or p.endswith("/v1/router/classify")
            or p.endswith("/v1/cache/lookup")
        ):
            return MemoryRole.READER
        # Agent Data-Plane, Sessions, Semantic Cache/Router & Managed Background Task routes
        if any(
            seg in p
            for seg in (
                "/v1/memory/events",
                "/v1/memory/documents",
                "/v1/memory/blocks",
                "/v1/sessions",
                "/v1/router",
                "/v1/cache",
                "/v1/traces",
                "/v1/playbooks",
                "/v1/tasks",
            )
        ):
            return MemoryRole.READER if m == "GET" else MemoryRole.AGENT
        # Safe default: GET is READER, any other mutating request requires AGENT
        return MemoryRole.READER if m == "GET" else MemoryRole.AGENT

    def authorize_tenant_and_scope(
        self,
        principal: AuthPrincipal,
        target_tenant_id: str | None = None,
        target_app_name: str | None = None,
        target_user_id: str | None = None,
    ) -> None:
        """Prevents cross-tenant spoofing at the HTTP/MCP boundary."""
        if not self.enforce_tenant_isolation:
            return
        if principal.has_role(MemoryRole.PLATFORM_ADMIN) and principal.tenant_id == "*":
            return
        resolved_tenant = target_tenant_id
        resolved_app = target_app_name
        if target_app_name and ":" in target_app_name:
            t_prefix, a_suffix = target_app_name.split(":", 1)
            resolved_tenant = resolved_tenant or t_prefix
            resolved_app = a_suffix
        if resolved_tenant and resolved_tenant != principal.tenant_id:
            raise PermissionError(
                f"Tenant isolation violation: principal tenant '{principal.tenant_id}' "
                f"cannot access tenant '{resolved_tenant}'"
            )
        if principal.allowed_apps is not None and resolved_app:
            if resolved_app not in principal.allowed_apps and target_app_name not in principal.allowed_apps:
                raise PermissionError(
                    f"App scope violation: principal '{principal.subject}' not allowed on app '{resolved_app}'"
                )
        if principal.allowed_users is not None and target_user_id:
            if target_user_id not in principal.allowed_users:
                raise PermissionError(
                    f"User scope violation: principal '{principal.subject}' not allowed on user '{target_user_id}'"
                )


class ApiRateLimiter:
    """
    Bounded sliding-window per-principal / per-client API rate limiter (returns 429 when exceeded).
    - Evicts expired keys and caps memory at `max_keys` (default 10,000) so key tables never grow unbounded.
    - When `redis_client` is provided, uses atomic Redis `INCR` + `EXPIRE` for cross-pod distributed limiting.
    """

    def __init__(
        self,
        default_rpm: int = 600,
        window_sec: float = 60.0,
        max_keys: int = 10_000,
        redis_client: Any = None,
        redis_client_getter: Callable[[], Awaitable[Any]] | None = None,
        observability: "MemoryObservability | None" = None,
        fail_closed_on_redis_error: bool = False,
    ):
        self.default_rpm = default_rpm
        self.window_sec = window_sec
        self.max_keys = max_keys
        self.redis_client = redis_client
        self.redis_client_getter = redis_client_getter
        self.observability = observability
        self.fail_closed_on_redis_error = fail_closed_on_redis_error
        self.redis_fallback_count: int = 0
        self._last_redis_warn_ts: float = 0.0
        self._hits: dict[str, deque[float]] = {}

    def _prune_stale_keys(self, now: float) -> None:
        if len(self._hits) < self.max_keys:
            return
        stale = [k for k, q in self._hits.items() if not q or (now - q[-1]) > self.window_sec]
        for k in stale:
            del self._hits[k]
        # If still at capacity, drop oldest-seen keys (FIFO)
        while len(self._hits) >= self.max_keys:
            oldest_key = next(iter(self._hits))
            del self._hits[oldest_key]

    def check_and_record(self, key: str, max_rpm: int | None = None) -> bool:
        limit = max_rpm if max_rpm is not None else self.default_rpm
        now = time.monotonic()
        q = self._hits.get(key)
        if q is not None:
            while q and (now - q[0]) > self.window_sec:
                q.popleft()
            if not q:
                del self._hits[key]
                q = None
        if q is None:
            self._prune_stale_keys(now)
            q = deque()
            self._hits[key] = q
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    _LUA_FIXED_WINDOW_INCR = (
        "local c = redis.call('INCR', KEYS[1]); "
        "if c == 1 or redis.call('TTL', KEYS[1]) == -1 then "
        "redis.call('EXPIRE', KEYS[1], ARGV[1]); "
        "end; "
        "return c"
    )

    async def async_check_and_record(self, key: str, max_rpm: int | None = None) -> bool:
        """Uses atomic Redis Lua fixed-window counter when Redis is configured, with telemetry & configurable fail-closed behavior."""
        limit = max_rpm if max_rpm is not None else self.default_rpm
        client = self.redis_client
        if client is None and self.redis_client_getter is not None:
            try:
                client = await self.redis_client_getter()
            except Exception as exc:
                self._record_redis_error(exc)
                if self.fail_closed_on_redis_error:
                    return False
                return self.check_and_record(key, max_rpm=limit)

        if client is not None:
            try:
                bucket = int(time.time() // max(1.0, self.window_sec))
                rkey = f"adk_mem:rl:{key}:{bucket}"
                ttl_sec = int(self.window_sec) + 2
                if hasattr(client, "eval"):
                    count = await client.eval(
                        self._LUA_FIXED_WINDOW_INCR, 1, rkey, ttl_sec
                    )
                else:
                    count = await client.incr(rkey)
                    if count == 1:
                        await client.expire(rkey, ttl_sec)
                return int(count) <= limit
            except Exception as exc:
                self._record_redis_error(exc)
                if self.fail_closed_on_redis_error:
                    return False
        return self.check_and_record(key, max_rpm=limit)

    def _record_redis_error(self, exc: BaseException) -> None:
        self.redis_fallback_count += 1
        if self.observability is not None:
            self.observability.inc("rate_limiter_redis_fallback")
        now_mono = time.monotonic()
        if (now_mono - self._last_redis_warn_ts) >= 30.0:
            self._last_redis_warn_ts = now_mono
            mode = "FAIL-CLOSED (rejecting 429)" if self.fail_closed_on_redis_error else "FAIL-OPEN (per-pod memory fallback)"
            logger.warning(
                "ApiRateLimiter Redis error (%s, total_fallbacks=%d): %s",
                mode,
                self.redis_fallback_count,
                exc,
            )


class MemoryObservability:
    """
    OpenTelemetry-instrumented + Prometheus-exportable observability collector.
    Emits real OpenTelemetry spans (`start_as_current_span`) when `opentelemetry-api`
    is installed, while always maintaining in-process counters, percentile summaries,
    and Prometheus `_bucket` / `_sum` / `_count` histograms for `/v1/metrics` & `/metrics`.
    """

    HISTOGRAM_BUCKETS_MS: tuple[float, ...] = (
        5.0,
        10.0,
        25.0,
        50.0,
        100.0,
        250.0,
        500.0,
        1000.0,
        2500.0,
        5000.0,
    )

    def __init__(self, service_name: str = "agentic-composite-memory"):
        self.service_name = service_name
        self.counters: dict[str, int] = defaultdict(int)
        self.latencies_ms: dict[str, list[float]] = defaultdict(list)
        self._hist_counts: dict[str, dict[float, int]] = defaultdict(
            lambda: {b: 0 for b in self.HISTOGRAM_BUCKETS_MS}
        )
        self._hist_total_count: dict[str, int] = defaultdict(int)
        self._hist_total_sum: dict[str, float] = defaultdict(float)
        self._otel_trace_mod: Any = None
        self._otel_tracer: Any = None
        self.refresh_tracer()

    def refresh_tracer(self) -> Any:
        try:
            from opentelemetry import trace  # type: ignore[import-not-found]

            self._otel_trace_mod = trace
            self._otel_tracer = trace.get_tracer(self.service_name)
        except ImportError:
            self._otel_trace_mod = None
            self._otel_tracer = None
        return self._otel_tracer

    def inc(self, metric_name: str, amount: int = 1) -> None:
        self.counters[metric_name] += amount

    def observe_latency(self, operation: str, duration_ms: float) -> None:
        val = max(0.0, round(float(duration_ms), 2))
        bucket = self.latencies_ms[operation]
        bucket.append(val)
        if len(bucket) > 1000:
            del bucket[:-1000]
        h_buckets = self._hist_counts[operation]
        for le_bound in self.HISTOGRAM_BUCKETS_MS:
            if val <= le_bound:
                h_buckets[le_bound] += 1
        self._hist_total_count[operation] += 1
        self._hist_total_sum[operation] += val

    @contextmanager
    def observe_span(
        self,
        operation: str,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[Any]:
        """
        Records an OpenTelemetry span (when `opentelemetry-api` is installed) AND
        measures operation latency into Prometheus histograms + `/v1/metrics`.
        """
        t0 = time.perf_counter()
        tracer = (
            self._otel_trace_mod.get_tracer(self.service_name)
            if self._otel_trace_mod is not None
            else self._otel_tracer
        )
        req_id = get_current_request_id()
        principal = get_current_principal()

        if tracer is None:
            try:
                yield None
            finally:
                self.observe_latency(f"{operation}_ms", (time.perf_counter() - t0) * 1000.0)
            return

        with tracer.start_as_current_span(operation) as span:
            if span is not None and hasattr(span, "set_attribute"):
                if req_id:
                    span.set_attribute("memory.request_id", req_id)
                if principal is not None:
                    span.set_attribute("memory.principal_tenant", principal.tenant_id)
                    span.set_attribute("memory.principal_subject", principal.subject)
                for k, v in (attributes or {}).items():
                    if v is not None:
                        span.set_attribute(
                            f"memory.{k}",
                            v if isinstance(v, (bool, int, float, str)) else str(v),
                        )
            try:
                yield span
            except Exception as exc:
                if span is not None:
                    if hasattr(span, "record_exception"):
                        span.record_exception(exc)
                    if self._otel_trace_mod is not None and hasattr(
                        self._otel_trace_mod, "StatusCode"
                    ):
                        span.set_status(
                            self._otel_trace_mod.Status(
                                self._otel_trace_mod.StatusCode.ERROR, str(exc)
                            )
                        )
                raise
            finally:
                self.observe_latency(f"{operation}_ms", (time.perf_counter() - t0) * 1000.0)

    def snapshot(self) -> dict[str, Any]:
        latency_summary: dict[str, dict[str, float]] = {}
        for op, vals in self.latencies_ms.items():
            if not vals:
                continue
            s = sorted(vals)
            n = len(s)
            latency_summary[op] = {
                "count": float(n),
                "avg_ms": round(sum(s) / n, 2),
                "p50_ms": s[int(0.50 * (n - 1))],
                "p95_ms": s[int(0.95 * (n - 1))],
                "max_ms": s[-1],
            }
        return {
            "service": self.service_name,
            "otel_enabled": self._otel_tracer is not None,
            "counters": dict(self.counters),
            "latencies": latency_summary,
        }

    @staticmethod
    def _sanitize_metric_token(raw: str) -> str:
        cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", raw.strip()) or "unnamed"
        if cleaned[0].isdigit():
            cleaned = f"_{cleaned}"
        return cleaned

    def to_prometheus_text(self) -> str:
        lines: list[str] = []
        merged_counters: dict[str, int] = defaultdict(int)
        for k, v in self.counters.items():
            safe_k = f"adk_memory_{self._sanitize_metric_token(k)}_total"
            merged_counters[safe_k] += int(v)
        for safe_k in sorted(merged_counters):
            lines.append(f"# TYPE {safe_k} counter")
            lines.append(f"{safe_k} {merged_counters[safe_k]}")

        merged_latencies: dict[str, list[float]] = defaultdict(list)
        for op, vals in self.latencies_ms.items():
            if not vals:
                continue
            base = f"adk_memory_{self._sanitize_metric_token(op)}"
            merged_latencies[base].extend(vals)

        for base in sorted(merged_latencies):
            s = sorted(merged_latencies[base])
            n = len(s)
            metrics = (
                (f"{base}_count", "gauge", float(n)),
                (f"{base}_avg_ms", "gauge", round(sum(s) / n, 2)),
                (f"{base}_p50_ms", "gauge", s[int(0.50 * (n - 1))]),
                (f"{base}_p95_ms", "gauge", s[int(0.95 * (n - 1))]),
                (f"{base}_max_ms", "gauge", s[-1]),
            )
            for m_name, m_type, m_val in metrics:
                lines.append(f"# TYPE {m_name} {m_type}")
                lines.append(f"{m_name} {m_val}")

        # Emit true cumulative Prometheus histograms (`_bucket`, `_sum`, `_count`)
        merged_hist_buckets: dict[str, dict[float, int]] = defaultdict(
            lambda: {b: 0 for b in self.HISTOGRAM_BUCKETS_MS}
        )
        merged_hist_cnt: dict[str, int] = defaultdict(int)
        merged_hist_sum: dict[str, float] = defaultdict(float)
        for op, total_cnt in self._hist_total_count.items():
            if total_cnt <= 0:
                continue
            hbar = f"adk_memory_{self._sanitize_metric_token(op)}_histogram"
            for le_bound in self.HISTOGRAM_BUCKETS_MS:
                merged_hist_buckets[hbar][le_bound] += self._hist_counts[op][le_bound]
            merged_hist_cnt[hbar] += total_cnt
            merged_hist_sum[hbar] += self._hist_total_sum[op]

        for hbar in sorted(merged_hist_cnt):
            lines.append(f"# TYPE {hbar} histogram")
            for le_bound in self.HISTOGRAM_BUCKETS_MS:
                le_str = int(le_bound) if le_bound.is_integer() else le_bound
                lines.append(f'{hbar}_bucket{{le="{le_str}"}} {merged_hist_buckets[hbar][le_bound]}')
            lines.append(f'{hbar}_bucket{{le="+Inf"}} {merged_hist_cnt[hbar]}')
            lines.append(f"{hbar}_sum {round(merged_hist_sum[hbar], 2)}")
            lines.append(f"{hbar}_count {merged_hist_cnt[hbar]}")

        return "\n".join(lines) + "\n"
