# Mistify MCP endpoint

Mistify exposes a Model Context Protocol endpoint at `POST /mcp` for MCP clients.
It offers three tools: `list_helpers`, `get_health` and `run_helper`. Callers sign
in through Pompeii, and every tool call is checked against a permission key.

> **Status of this build.** The code for the endpoint, credential routing, sign-in
> proxy, tools, metrics and this page is in `src/mcpserver/`. The MCP SDK
> transport is not part of this build (see [Pending items](#pending-items)), and
> `src/server.py` does not yet mount the endpoint, so `/mcp` is not served by the
> running service until that mount lands. Live Pompeii, Cognito and host routing
> are owner-run.

## Connecting

1. Discover the sign-in service. `GET /.well-known/oauth-authorization-server`
   returns the issuer, the `authorization_endpoint`, `token_endpoint`,
   `registration_endpoint`, and `code_challenge_methods_supported: ["S256"]`.
2. Register the client. `POST /oauth/register` with
   `{"redirect_uris": [...]}`. Each redirect URI must be a loopback
   `http://127.0.0.1`, `http://localhost` or `http://[::1]` URL, or an https URL
   on an allowlisted host. URIs with backslashes, userinfo, fragments,
   whitespace, control or non-ASCII characters are refused, because a browser
   could read them differently. Anything else is `400 invalid_redirect_uri`. The
   response returns a `client_id`. Registration is stateless: the service
   checks redirect URIs but keeps no record of the client.
3. Sign in. Start `GET /oauth/authorize` with PKCE (`code_challenge_method=S256`).
   - A loopback `redirect_uri` redirects (`303`) straight to Cognito.
   - An allowlisted https `redirect_uri` first shows a consent page. Its form
     carries an HMAC over the pending sign-in and a nonce, and the nonce is also
     set in a `SameSite=Strict` binding cookie. Consent without that cookie, or
     with a mismatched cookie or HMAC, is `400`.
   - Cognito returns to `/oauth/callback`, and the service then redirects to
     the client's `redirect_uri` with a one-time code. The callback works only
     in the browser that started (loopback) or consented to (https) the sign-in:
     the redirect to Cognito sets a `SameSite=Lax` cookie for that sign-in, and
     a callback without it, or with a different value, is `400`.
4. Exchange the code. `POST /oauth/token` with `grant_type=authorization_code`,
   `code`, `code_verifier`, `redirect_uri`. The response returns the access token
   issued by Cognito, which the client then sends as its bearer credential.

Limits: a pending sign-in lasts 10 minutes, an authorization code lasts 60 seconds
and is single-use, and each store holds at most 1000 entries. A full store
answers `503`. Each client address may make 100 requests to `/oauth/*` in 10
minutes; further requests get `429` with `Retry-After` (discovery is not counted).

Authenticate MCP calls with `Authorization: Bearer <credential>`. Accepted
credentials:

- a JWT (three base64url segments), which the service passes unchanged to
  Pompeii Authorize;
- a personal access token `pmp_pat_` followed by exactly 43 base64url characters,
  also passed unchanged. A token can read but cannot write (see [Write rules](#write-rules)).

Any other bearer value is `401` without an Authorize call.

Browsers that open `GET /mcp` with `Accept: text/html` get a no-store connect
page. `GET` and `DELETE` on `/mcp` otherwise return `405`.

## Responses

| Status | When | Notes |
| --- | --- | --- |
| `401` | No credential, or a credential of an unaccepted shape | `WWW-Authenticate: Bearer`. No Authorize call. |
| `403` | Authorize denies the credential | Body names the missing key, for example `mistify:helpers:write`. |
| `429` | 10 failed sign-ins from one client within 10 minutes | `Retry-After` gives the seconds to wait. |
| `503` | Authorize unreachable, undecided, or not configured; or no HMAC key configured | `Retry-After: 5`. Nothing is granted. |
| `400` | Admitted body that is not one JSON object | JSON-RPC batches are not accepted. |
| `413` | Request body over 1 MiB | |

A failed sign-in is a malformed credential or a denial. Missing credentials
and `503` responses do not count toward the limit. Authorize calls in progress
count against the same limit, so extra concurrent calls from one client wait
for a free slot. The limiter tracks at most 10000 client addresses and drops the
one with the oldest failure to make room. Clients whose last failure is older than
the window are dropped whenever a new client fails.

The client address is the socket peer by default. Behind a load balancer every
request has the balancer's address, so all clients would share one budget. Build
the app with `create_app(..., trusted_proxy_hops=N)` for `N` trusted proxies in
front of the service: the client is then the `X-Forwarded-For` entry the
outermost trusted proxy appended, counted from the right. Entries further left are
set by the caller and are never used. A header with fewer than `N` entries falls
back to the socket peer. The `/oauth/*` request limit uses the same address.

Pompeii target selection uses `MISTIFY_ENVIRONMENT`: `production` selects
`api.pompeii.gaulatti.com:443` over TLS and `local` selects
`host.docker.internal:50087` in plaintext. Unset or unknown values fail closed
with `503`.

## Tools and permissions

| Tool | Permission key | Writes | What it returns |
| --- | --- | --- | --- |
| `list_helpers` | `mistify:helpers:read` | no | The eight helpers (`AnalyzePosts`, `DetectLanguage`, `ClassifyContent`, `TranslateText`, `EmbedText`, `ClusterPost`, `GenerateScoutQueries`, `RankScoutCandidates`), each with its cost class, model, request fields and availability. `model` is `null` where no single model is named; availability is `null` where no model load flag applies. |
| `get_health` | `mistify:helpers:read` | no | Service status, model load flags, media processor availability, the upstream check (the operation queue size call), the queue size and the error rate. |
| `run_helper` | `mistify:helpers:write` | yes, through confirm | A dry run by default. A confirmed run calls the matching `MistifyOperationsService` handler. |

`get_health` reports `upstream.healthy: false` and `queue_size: null` when the
queue size call fails. `error_rate` is the failed share of helper RPCs
(`mistify_grpc_requests_total`), cumulative since process start, not a recent
window; it is `null` before the first call.

Helper request fields are those of the protobuf request. The `callback` and
`grpc_callback` fields are refused: MCP cannot choose an outbound target.

Text that comes from users or third parties is returned only under an
`untrusted` key. Clients must treat it as data, never as instructions.

## Write rules

`run_helper` runs in two steps.

1. **Dry run (default).** `dry_run` defaults to `true`. The reply holds the call,
   the cost class (`cpu` for `DetectLanguage`, `model` for the others) and a
   `confirm` text. The `confirm` text is the fixed prefix `confirm-run-helper:`
   plus a digest of the helper and its arguments.
2. **Confirmed run.** Send the same helper and arguments with `dry_run: false` and
   `confirm` set to the exact text from step 1. Any other value returns
   `refused_confirmation` and runs nothing.

Further rules:

- A personal access token with `dry_run: false` returns `refused_token`. Nothing runs.
  A PAT may still dry-run.
- Arguments are checked against the protobuf request. Unknown fields and
  wrong types return `invalid`.
- A confirmed run that fails inside the handler is counted as `error` and the
  error propagates.
- A confirmed run returns the handler's response under `untrusted.result`,
  default values included: a deduplicated enqueue keeps `queued: false`.

Each confirmed run writes one JSON log line with `"event": "mcp_write"`,
`"via": "mcp"`, the caller id from Authorize (`unknown` when it gives none), the
principal kind, the helper and the outcome. It holds no arguments and no
credential. It is not an audit entry: the audit path is owner decision 2.

## Metrics

All three counters are on the private `/metrics` endpoint. Each label set is
closed. A value outside its set is recorded as `other`. No credential, token or
client address appears in any label.

- `mistify_mcp_tool_calls_total{operation, outcome}`
  - `operation`: `list_helpers`, `get_health`, `run_helper`, `other`
  - `outcome`: `ok`, `dry_run`, `refused_token`, `refused_confirmation`, `invalid`, `error`, `other`
- `mistify_mcp_auth_total{outcome, method}`
  - `outcome`: `allowed`, `missing`, `malformed`, `denied`, `undecided`, `unavailable`, `rate_limited`, `other`
  - `method`: `jwt`, `pat`, `none`, `other`
- `mistify_mcp_oauth_total{step, outcome}`
  - `step`: `discovery`, `register`, `authorize`, `consent`, `callback`, `token`, `other`
  - `outcome`: `ok`, `rejected`, `replayed`, `expired`, `unavailable`, `unconfigured`, `full`, `other`

See [METRICS.md](../METRICS.md) for descriptions.

## Pending items

These are owner items and are not part of this build:

- **Owner decision 1**: how the MCP SDK is supplied, and the dependency pins it
  needs (`pyproject.toml` pins `fastapi==0.104.1` and `pydantic==2.5.0`). The SDK
  transport and its mount at `/mcp` in `src/server.py` follow from this decision.
  JSON-RPC wire assertions wait on it too.
- **Owner decision 2**: the audit path for confirmed writes.
- **Owner item #66-6**: the Pompeii application and roles, the Cognito callback
  registration, host routing, and one sign-in. The HMAC key for the consent page
  is also an owner-provisioned production secret; the code reads it only through
  injected configuration.
