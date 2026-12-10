# API Gateway Authentication & Token Lifecycle

## Overview
The Edge API Gateway enforces authentication and coarse-grained authorization for all external REST and gRPC traffic before routing requests to downstream microservices. Internal service-to-service communication uses mutual TLS (mTLS) with SPIFFE workload identities, whereas external clients authenticate via short-lived JSON Web Tokens (JWTs) or scoped API keys.

## JWT Signing and Key Rotation
External access tokens are signed using **RS256** (RSA with SHA-256) by the Identity Service and verified locally by the gateway using cached JWKS public keys.

- **Access token TTL**: 15 minutes (900 seconds).
- **Refresh token TTL**: 14 days, single-use with automatic rotation on every refresh call.
- **Key rotation cadence**: Signing keys rotate every **30 days** with a 48-hour overlap window where both the active and previous `kid` values remain valid in the `/.well-known/jwks.json` endpoint.
- **JWKS cache behavior**: The gateway refreshes JWKS asynchronously every 5 minutes and triggers an immediate out-of-band refresh if an unknown `kid` header appears (rate-limited to once per 30 seconds to prevent cache-busting DoS).

## Token Revocation and Emergency Invalidation
Because JWTs are stateless, immediate revocation relies on a Redis-backed **denylist** keyed by `jti` (JWT ID) with a TTL equal to the token's remaining lifetime.

1. When a user logs out or changes their password, the Identity Service writes the active `jti` to the Redis revocation cluster and deletes the family of refresh tokens.
2. If refresh token reuse is detected (indicating potential token theft), the entire token family is invalidated and an `AUTH_REFRESH_REUSE` security event is emitted to the audit log.
3. If Redis is unreachable during revocation lookup, the gateway fails **open** for standard read endpoints (`GET`) and fails **closed** (`503 Service Unavailable`) for sensitive mutation endpoints (`/v1/payments/*`, `/v1/admin/*`).

## Rate Limiting Headers
Every authenticated response includes standardized quota headers enforced via a sliding-window counter:

| Header | Meaning | Example |
| --- | --- | --- |
| `X-RateLimit-Limit` | Maximum requests per minute for tier | `1200` |
| `X-RateLimit-Remaining` | Remaining quota in current window | `847` |
| `X-RateLimit-Reset` | UTC epoch timestamp when window resets | `1773142800` |

Clients exceeding their tier limit receive HTTP `429 Too Many Requests` with a `Retry-After` header in seconds.
