# Security notes

## Secrets

- `config/secrets.env` is **gitignored**. It holds `TELEGRAM_BOT_TOKEN` and
  optional ACP API keys.
- `config/harness.yaml` is **gitignored** because it contains local paths.
- Only `.example` templates are tracked.
- The Telegram token is never printed in logs.
- `httpx` and `httpcore` log levels are raised to `WARNING` so raw request URLs
  are not logged.
- The poller uses `POST` form data to Telegram, not query strings, so the token
  does not appear in access logs.

## ACP authentication

The default engine spawns `devin acp`. It needs either:

1. `WINDSURF_API_KEY` or `ACP_API_KEY` set in `config/secrets.env`, or
2. the credentials file written by `devin auth login` or Devin Desktop:
   `~/.local/share/devin/credentials.toml`.

Other engines may use a different API key or credential source.

The systemd user unit loads `config/secrets.env`. If you run the unit under the
same user that is signed in to Devin Desktop, the credentials file is found
automatically and the harness works without putting the token in `secrets.env`.

## Model self-identification

The agent cannot reliably report the model it is running. The harness prefixes
a system-generated `Now running on model \`<model>\`.` line instead of asking
the agent to guess. Use `/status` as the source of truth.

## Persona files

Persona files (`SOUL.md`, `AGENTS.md`, `MEMORY.md`, etc.) live under the
configured `persona.profile_root`. The repository carries public examples under
`personas/`; private deployments should keep live identity outside the product
checkout. The harness reads them but
never writes to them — `/promote` appends to the per-chat
`sessions/<chat_id>/chat_PROMOTED.md` pocket, not the persona's `MEMORY.md`.

## HTTP/Telegram ingress

The FastAPI ingress is intended to run on a trusted or private network
(`127.0.0.1` by default). If you expose it externally, set `HARNESS_API_KEY` in
`config/secrets.env` (or the environment). When configured, **every** endpoint
requires the `X-API-Key` header — reads and mutations alike, including the
live runtime config endpoints and Telegram `POST /webhook` — compared with
`hmac.compare_digest` (constant-time).

Only `GET /health` stays open (uptime probes; it returns status fields only),
and the inbound receiver `POST`s `/mesh/receive`,
`/plugins/openclaw-mesh/webhook`, and `/ingress/{protocol}`, whose mesh
payloads carry their own Ed25519 signatures.

`GET /config` returns the live configuration with secrets redacted
*structurally*: any field whose name ends in `token`, `api_key`, `_key`,
`secret`, or `password` is masked (`***`) at any depth of the dump — including
credentials inside plugin config dicts, which a hand-listed path mask used to
ship verbatim.

## Sessions and runtime state

The `sessions/` directory and `sessions.jsonl` contain conversation data. They
are gitignored and should be treated as runtime state.

## Hindsight

The Hindsight backend is unauthenticated by default in the current environment
(`http://localhost:8888`). If an API key is needed later, set
`harness.memory.hindsight.api_key`; the backend sends it in the `authorization`
header.

Hindsight is treated as eventually consistent: failed retains are spooled locally
and retried; failed recalls fall back to local transcript search.

## ACP subprocess sandbox and self-restart

When `permission_mode` is `dangerous` (ACP `bypass`), the ACP subprocess can auto-approve
tool calls including shell execution. This would let the agent run
`systemctl --user restart <service>` and kill its own harness. To prevent that:

- `AcpClient` creates an isolated home for the subprocess with a private `XDG_RUNTIME_DIR`
  and unsets `DBUS_SESSION_BUS_ADDRESS`, so the subprocess cannot reach the user's systemd
  manager directly.
- A fake `systemctl` wrapper (plus `reboot`, `poweroff`, `shutdown`, and `halt`)
  is placed first on the subprocess's `PATH`. It forwards restart requests to the harness
  over a private Unix socket.
- The harness schedules the actual restart with `systemd-run --on-active=<delay>`
  after sending its reply, so the restart is graceful and the user sees a message
  before the service goes down.
- Restart requests are rate-limited and suppress `auto_continue` wakes so a single
  "restart now" thought cannot loop the service.
- Agent-initiated restarts are policy-gated in `RuntimeRestart._on_service_restart`
  (the convergence point for the control socket and the `harness_restart`
  `diploid-harness` MCP tool): the authorship plugin's `restart_enabled` toggle
  must be on, a non-empty `reason` is required, and the target unit must be in
  `harness.restart_allowed_units` (empty = the persona's own `<name>.service`).
  Rejections and accepted restarts are incident-recorded, and accepted restarts
  enqueue an operator notice to `harness.mesh.fallback_chat_id`. Operator doors —
  `POST /graceful-restart` and Telegram `/graceful_restart` — bypass the agent
  gate, but they do not bypass continuation evidence normalization.
  `restart_allowed_units` deliberately does not load from
  `sessions-*/runtime-overrides.yaml` — the policy boundary is not mutable
  through the channel it governs (only the fixed override sections `task`,
  `waker`, `timer`, `notifications`, `telegram`, `plugins` are).
- The control socket additionally requires a per-boot `DIPLOID_CONTROL_TOKEN`
  (random, in-memory only): each `ControlListener` generates its own and
  rejects `restart_service` requests without it, and the token reaches children
  only through the baked env — it never crosses the wire except inside a
  request to the socket that owns it. This closes the same-uid deputy case: a
  process that can connect to a *peer's* socket still cannot restart it,
  because it cannot produce the peer's token. In-process listeners sharing the
  stable path adopt the owner's token via a module-local registry, so a second
  same-pid client's children keep working. `control_ping` probes stay
  token-free — they only ever return pid/service.
- Restart continuation is written before the drain commit point. Structured
  intent may name only the closed probe set (`health_endpoint`,
  `service_active`, `mcp_tools_loaded`); provenance, nonce, and expiry are
  harness-assigned, and caller-supplied provenance is refusal evidence. Legacy
  operator omission is recorded as `legacy_absent_normalized`; agent-door
  omission uses the configured default probe policy or refuses. Explicit
  continuation intent for a non-self unit refuses before drain.
- The continuation report-formatting child is structurally constrained as a
  dedicated `devin acp --agent-type summarizer` process with no tool surface,
  an empty MCP list, an isolated ephemeral XDG data/cache home, and a created
  per-run working directory. Construction or output-validation failure is
  escalation evidence rather than silent fallback to a normal tool-capable
  child.
- Task-spawned ACP children (subagents, cron phantoms) get no restart channel at
  all: `TaskEngine._run_acp` builds their engine with `service_name=None`,
  so their `DIPLOID_CONTROL_SOCKET` points at an unbound dead-end path.
- Long-running background work is started through `harness_subagent` (the
  `diploid-harness` MCP tool), which runs in a fresh AcpEngine via the TaskEngine.
  The parent turn can be stopped while the subagent continues, and the harness
  starts a new turn with the result.
