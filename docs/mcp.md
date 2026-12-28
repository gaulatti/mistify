# Mistify MCP endpoint

Mistify exposes a Model Context Protocol endpoint at `POST /mcp` for MCP clients.
It offers three tools: `list_helpers`, `get_health` and `run_helper`. Callers sign
in through Pompeii, and every tool call is checked against a permission key.

The transport is the official `mcp` Python SDK in stateless JSON mode: each POST
carries one JSON-RPC message and gets one JSON reply (a notification gets `202` and
no body). No session is kept. The SDK code is in `src/mcpserver/sdk.py`; the gate,
OAuth proxy, tools and metrics are in the rest of `src/mcpserver/`.

> **Status of this build.** The endpoint is mounted by `src/server.py`. No Pompeii
> Authorize client is in this repository, so every bearer credential is refused
> `503` until one is injected, and the OAuth sign-in proxy answers `503` until its
> settings are injected. Live Pompeii, Cognito, host routing and the production
> HMAC key are owner items (see [Connecting](#connecting)).

## Connecting

Browser visits to `GET /mcp` with an HTML-preferred `Accept` header show the
self-contained shared Bleecker sign-in frame. The hosted-client consent page
uses the same frame and keeps its POST form, binding cookie and HMAC validation;
the page does not load scripts or external resources.

### Sign-in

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

### Calling the endpoint

Authenticate MCP calls with `Authorization: Bearer <credential>`. Accepted
credentials:

- a JWT (three base64url segments), which the service passes unchanged to
  Pompeii Authorize;
- a personal access token `pmp_pat_` followed by exactly 43 base64url characters,
  also passed unchanged. A token can read but cannot write (see [Write rules](#write-rules)).

Any other bearer value is `401` without an Authorize call. The JSON-RPC methods
served are `initialize`, `ping`, `tools/list` and `tools/call`; another method is
a JSON-RPC `-32601` error. JSON-RPC errors arrive with HTTP `200`.

Browsers that open `GET /mcp` with `Accept: text/html` get a no-store connect
page. `GET` and `DELETE` on `/mcp` otherwise return `405`.

### Responses

| Status | When | Notes |
| --- | --- | --- |
| `401` | No credential, or a credential of an unaccepted shape | `WWW-Authenticate: Bearer`. No Authorize call. |
| `403` | Authorize denies the credential | Body names the missing key, for example `mistify:helpers:run`. |
| `429` | 10 failed sign-ins from one client within 10 minutes | `Retry-After` gives the seconds to wait. |
| `503` | Authorize unreachable, undecided, or not configured; or no HMAC key configured | `Retry-After: 5`. Nothing is granted. |
| `400` | Admitted body that is not one JSON object | JSON-RPC batches are not accepted. |
| `413` | Request body over 1 MiB | |

A failed sign-in is a malformed credential or a denial. Missing credentials
and `503` responses do not count toward the limit. Authorize calls in progress
count against the same limit, so extra concurrent calls from one client wait
for a free slot. The limiter tracks at most 10000 client addresses and drops the
one with the oldest failure to make room.

Pompeii target selection uses `MISTIFY_ENVIRONMENT`: `production` selects
`api.pompeii.gaulatti.com:443` over TLS and `local` selects
`host.docker.internal:50087` in plaintext. Unset or unknown values fail closed
with `503`.

### Owner items

These are not part of this build and are done by the owner after landing:

- **Owner item 66-6**: the Pompeii application and its roles, the Cognito callback
  registration, host routing, the production OAuth consent HMAC key, one sign-in
  from Claude, and the live acceptance lines.
- The Pompeii Authorize client (a connector injected into `build_authorizer`)
  and the OAuth settings (`OAuthSettings`) are wired by the owner when the
  production values exist; until then the endpoint and the sign-in proxy fail
  closed.
- The audit entry for confirmed writes is not part of this build: the objective
  excludes it (owner decision 1). Confirmed writes write one structured log line
  only (see [Write rules](#write-rules)).
- **Cognito token exchange**: `make_exchange` in `src/mcpserver/cognito.py` builds
  the exchange the callback calls. It posts the code, `redirect_uri` and client id
  to an https token endpoint through an injected HTTP client, with HTTP Basic
  credentials when a client secret is given. Any transport error, non-200 status
  or response without an `access_token` makes the callback answer 503 and the
  sign-in is not reused. The token endpoint, client id and any secret are
  owner-provisioned configuration. The `src/server.py` mount does not supply them
  yet, so `/oauth/*` answers 503 in this build.

## Tools and permissions

| Tool | Permission key | Writes | What it returns |
| --- | --- | --- | --- |
| `list_helpers` | `mistify:helpers:read` | no | The eight helpers (`AnalyzePosts`, `DetectLanguage`, `ClassifyContent`, `TranslateText`, `EmbedText`, `ClusterPost`, `GenerateScoutQueries`, `RankScoutCandidates`), each with its cost class, model, request fields and availability. `model` is `null` where no single model is named; availability is `null` where no model load flag applies. |
| `get_health` | `mistify:helpers:read` | no | Service status, model load flags, media processor availability, the upstream check (the operation queue size call), the queue size and the error rate. |
| `run_helper` | `mistify:helpers:run` | yes, through confirm | A dry run by default. A confirmed run calls the matching `MistifyOperationsService` handler. |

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

Each confirmed run writes one JSON log line with `"event": "mcp_write"`,
`"via": "mcp"`, the caller id from Authorize (`unknown` when it gives none), the
principal kind, the helper and the outcome. It holds no arguments and no
credential. It is a log line, not an audit entry.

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
