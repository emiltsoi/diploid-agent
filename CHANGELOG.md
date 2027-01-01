# Changelog

## Unreleased

### Added

- **Disabled-by-default operator permission control plane**: agy exact
  read-file permission requests can be mediated through a harness-owned
  coordinator and a narrow Telegram approval surface when explicitly
  configured. Approval is one-shot only: `Allow once` releases exactly one
  ACP request, `Deny` uses a once-scoped rejection or cancellation, and no
  static allowlist or persistent grant is mutated. The control plane carries
  strict operator/chat/message binding, foreground-lane provenance, repeat
  suppression, fail-closed expiry/cancellation, schema-versioned durable
  audit rows, and separate authority/wire/render evidence.
- **Operator permission hardening evidence**: protected-path hard denies,
  malformed-evidence rejection, realistic fake-child ACP integration
  coverage, strict HTTP decision ingress, send-only Telegram rendering, and
  poller interception are covered by the validation matrix in
  `docs/operator-permission-validation.md`.
- **Scoped agy write-file mediation**: `substrate.write_file_allowlist` can
  statically permit exact write/edit requests beneath operator-configured
  paths. The same paths are rendered into the child seatbelt writable set so
  the ACP permission grant and OS sandbox remain aligned; writes outside the
  configured subtree remain fail-closed.
- **Grant-mediated agy MCP calls**: `call_mcp_tool` permission requests are
  allowed only for unexpired configured server/tool grants. Contained MCP
  children can receive harness credentials only when the grant explicitly
  permits them, endpoint networking can include declared loopback and
  literal-IPv4 peer ports, and lifecycle roots/progress notifications pass
  the bridge without weakening request policy.

### Security boundary

- This machinery is not hard containment and does not prove that a
  noncompliant or compromised child cannot read or write files. The operator
  approval plane mediates compliant exact-read permission requests only; it
  does not dynamically approve write, shell, MCP, or network operations.
  Statically configured write-file and MCP grants remain synchronous
  operator-configured substrate policy. There are no persistent grants or
  allow-always semantics in the operator approval plane, no startup
  reconciliation or rehydrated authority for stale crash keyboards, and
  seatbelt/network containment remains a separate boundary with its own
  documented limits. In particular, literal-IPv4 `peer_endpoints` enforce only
  the declared port in macOS seatbelt, not the remote host, and endpoint
  networking currently includes the documented local mDNSResponder unix-socket
  compatibility grant.

### Fixed

- **Restored `https-outbound` child network rendering**: the strict-v1
  seatbelt renderer again emits the declared TCP 443 egress rule for
  validated external-remote child grants instead of building a profile with
  no outbound network rule. Harness URL/key material remains fail-closed
  outside the loopback-scoped harness/endpoints network modes. The correction
  is covered by offline rendered-profile regression tests.

## 0.6.25 — 2026-12-31

### Changed

- **agy `read_file_allowlist` gains subtree semantics**: an allowlist entry
  now covers itself and every descendant via component-wise `Path.parents`
  matching — a directory entry grants the whole subtree (including entries
  for directories that don't exist yet, e.g. a lazily-created Telegram
  `inbox/`), a file entry still grants exactly itself, and symlinks
  canonicalising outside the allowlisted path remain denied. Previously
  every readable file had to be enumerated individually, which made dynamic
  inbound files unreadable. Fail-closed rejection of non-allowlisted reads
  is unchanged.

## 0.6.24 — 2026-12-31

### Changed

- **Subagent model pins fail loudly**: when a caller passes an explicit
  `model` to `harness_subagent` and the spawned ACP session reports a
  different effective model, the task now fails *before the prompt is sent*
  (`stop_reason: model_mismatch`) instead of silently running on the spawn
  fallback. Previously a rejected `session/set_config_option` only logged a
  warning — e.g. `gpt-6-3-astra-max` (not a real name) dispatched as
  `swe-2-1-max` and reported `completed`. The check compares the requested
  pin against the post-set effective model, not the advertised picker list
  (which is not the complete accepted set); unpinned dispatches are
  unaffected.
- **Dispatch rows carry model truth**: `DispatchStore` persists
  `requested_model` (explicit pin only) and `effective_model` (post-spawn
  readback); `harness_subagent_status` surfaces both plus the rejection
  error naming the advertised model set.

## 0.6.23 — 2026-12-30

### Added

- **Described compact skills index**: the pressure-mode `## Available skills`
  block now renders `/{name} — {description}` entries instead of a names-only
  list, bounded by two new config levers —
  `harness.skills_index_desc_chars` (per-description cap, default 60; `0`
  restores the names-only one-liner byte-for-byte) and
  `harness.skills_index_max_chars` (whole-block cap, default 1400; `0`
  uncapped). Overflow emits whole entries only plus a
  `… +N more — call skills_index (MCP)` tail with the true hidden count.
- **`skills_index` catalog surface**: `SkillManager.skill_catalog_text`
  renders the full untruncated catalog (name, enabled state, full
  description, triggers) behind `GET /skills/index/{chat_id}` — the
  read-more surface for whatever the compact index elides.

## 0.6.22 — 2026-12-30

### Added

- **Per-slot prompt budget** (`harness.prompt_budget`, slot name -> max chars):
  a single config map consumed by `_apply_prompt_blocks` after
  allow/deny/caps, so injection sizes are governed from one table instead of
  scattered per-plugin caps. Empty default preserves current behavior.
- **Bounded recall under pressure**: `memory.recall_small_mode_chars` caps
  recalled text when soul mode is `small` (was binary zero-or-full);
  `memory.recall_floor_chars` runs a bounded long-term recall slice when
  recall is otherwise off — a floor that mirrors the fresh-mode auto-recall
  path. Both default off.

### Changed

- **Unified shed-order**: `SOUL_SLOTS`, `PROMPT_REQUIRED_SLOTS`,
  `PROTECTED_SLOTS`, and `WAKE_TRIM_STEPS` now derive from one `SLOT_TIERS`
  table (tier, force_inject, required per slot) — force-inject semantics
  unchanged. `working_memory` is promoted to never-shed (it holds the live
  thread itself); equivalence to the prior ordering is pinned by a
  baseline-fixture test.
- **Render-matrix regression suite**: prompt assembly is exercised across
  normal/small/full/fresh/handoff modes against real soul plugins, asserting
  no guaranteed byte-class disappears.

## 0.6.21 — 2026-12-30

### Changed

- **Environment-over-secrets precedence**: ambient environment variables now
  deliberately override `secrets.env` values (previously the file won).
- **Cron quiet-task semantics**: standing `__cron__` plans suppress
  `plan_completed` ceremony — a quiet clean success enqueues no wake; a
  failure enqueues exactly one `plan_task_update`.
- **Per-session turn numbering**: implicit new sessions restart turn
  numbering, so wake markers land at turn 1.
- **Plugin dry-run containment**: HTTP plugin add/update dry-runs now
  validate via subprocess sandbox instantiation rather than importing the
  candidate module inside the harness process.

### Fixed

- **agy containment, permission, and MCP bridge hardening**: permission
  decisions fail closed on malformed wire shapes while preserving valid
  legacy positional allow; bridged-child admission, transport lifecycle,
  and shared-operator hardening residuals from the containment review arc.
- **Telegram edit/summarize storms and redaction**: stopped
  `editMessageText` and summarizer churn, hardened log redaction, and cut
  log/UI noise on steady-state chats.
- **Restart/cron escape paths**: hardened skills/config/routes
  boundaries, blocked restart and cron escape surfaces, and fixed the
  macOS launchd wrapper.
- **Task-engine dependent start**: completions now auto-start only tasks
  that actually depend on the finished task — independent READY tasks
  require an explicit start, fixing a race where fast completions claimed
  cron-materialized tasks and the cron service misread its own start as
  failure.
- **Turn/fold integrity**: reconcile alignment, rehydrate boundaries,
  active-turn leaks, session isolation, and manual-fold atomicity.
- **`on_turn_error` visibility**: handled engine `ValueError`/`KeyError`
  paths still return the user-safe `ChatResult`, but the plugin hook now
  fires before return so cleanup and observability are preserved.
- **Plugin hot-swap persistence**: runtime plugin add/remove/toggle/
  rollback mutations set the overrides flag so they persist to
  `runtime-overrides.yaml` again.
- **Idle fsyncs and drain wakes**: cut idle-directory fsync work,
  preserved drain wakes, aggregated plugin health reporting, and hardened
  plugins/metrics paths. Windows directory fsync is a `_compat.fsync_dir`
  no-op; `safe_dir_name` hardened.
- **Watchdog/waker/probes and CI**: hardened watchdog/waker/probe paths,
  redacted privacy-scan stderr, and gated PyPI publish on CI success.

## 0.6.20 — 2026-12-25

### Added

- **Append-only turn-metrics ledger**: durable per-turn metrics rows in
  `turns.jsonl`.

- **Scoped read-only file-memory MCP machinery**: offline scoped-memory routing
  now has a network-free stdio server bound to one exact pre-existing memory
  root. `ScopedFileMemoryBackend` hard-pins read-only file access without
  `sessions_root`/`chat_id` derivation, exposes privacy-minimized shape-only
  evidence, and the `diploid-scoped-memory` server exposes exactly
  `scoped_memory_recall` and `scoped_memory_status` with no write, namespace,
  harness endpoint, or credential surface. This is machinery only; it does not
  wire or authorize any live seat, memory exception, or production integration.

- **agy MCP trust/capability policy schema**: agy MCP policy now has an
  explicit neutral trust class (`t0` through `t3`) and every server grant
  must declare exact capability classes. Trust classes are only ceilings;
  they never imply grants. Memory, mesh, self-state/control-plane, and
  exceptional external capabilities require exact acknowledgements, stdio
  grants require exact command/argv pins, wildcard tool grants are invalid,
  and remote HTTP transport acceptance requires an explicit external-remote
  capability declaration. Policies expose a canonical digest plus a
  privacy-minimized `agy-mcp-policy-evidence/v2` summary surface.

- **agy MCP grant lifecycle metadata**: grants may now carry timezone-aware
  `granted_at`, `review_after`, `expires_at`, and `renewal_of` lineage.
  Review-due state is non-denying evidence; expiry is fail-closed at policy
  load/update, delivery admission/reconciliation, and every mediated stdio
  bridge request/notification. Direct HTTP grants cannot carry `expires_at`
  because the bridge cannot enforce expiry after handing URL/headers to agy.

- **Server-reported ACP context truth**: standard `usage_update`
  notifications are captured centrally per exact session as privacy-safe
  scalar snapshots. Context-window resolution now prefers explicit
  operator override, then fresh same-session server-reported size, then
  substrate catalog data, with malformed, cross-session, stale, or
  historical observations denied as live truth.

### Changed

- **agy MCP policy migration**: existing non-empty agy MCP grant configs must
  add an explicit trust class, capability classes, and exact stdio launch
  pins; wildcard `tools=["*"]` grants must be re-enumerated as exact tool
  names. Lifecycle fields are additive and optional, but any lifecycle field
  requires `granted_at`, and direct HTTP grants must not add `expires_at`.
  The empty default-deny policy is unchanged.

- **Context occupancy semantics**: fresh server-reported `used` tokens are
  preferred for occupancy and pressure when valid, falling back to the
  prompt response's input-token measurement. `input_percent` keeps its
  historical prompt-input meaning; server usage, occupancy source, and
  window provenance are reported separately, and `available_tokens` now
  reflects the selected occupancy measurement.

## 0.6.19 — 2026-12-23

### Added

- **agy substrate home containment**: lane-gated substrate profiles pin
  each agy lane's state authority to a shared-operator model —
  `SubstrateHome` splits seat roots, process-home policy, state layout,
  and writable roots, and `devin_home`→operator-home guards keep cleanup,
  pid markers, MCP writes, sweep, and XDG/control paths unreachable from
  the child.
- **Devin ACP substrate seam**: Devin ACP behavior is extracted behind a
  substrate interface so agy lanes run the same engine under containment,
  with an offline-first ACP probe harness for boundary verification.
- **agy MCP child policy enforcement**: bridged MCP children are admitted
  fail-closed under launch-pinned command/args/cwd, env re-sanitization,
  hard-allowed lifecycle methods, methods-as-notification-channel grants,
  and privacy-safe failure counters; policy updates revoke through a sync
  `revoke_child` path.
- **Per-child OS containment (strict-v1, offline machinery)**: seatbelt
  profile builder with deny-default posture, ordered re-deny of the
  operator home, literal-`localhost` endpoint classes (numeric endpoints
  rejected), a signal-denial matrix, unified-log denial diagnosis, and a
  builder-versioned profile digest.
- **agy containment residual-validation suite**: synthetic fixtures close
  the strict-v1 validation matrix — filesystem, network, process
  inheritance, cleanup, schema coherence, and restart failure behavior.

### Fixed

- **Telegram poller fd exhaustion**: typing-indicator and wake-display
  threads now close their thread-local `httpx.Client` on exit. The leak
  pinned ~35 dead sockets/day; past the launchd 256-fd soft limit every
  new open failed — Telegram sends surfaced as DNS errors and inbound
  `/chat` forwards were dropped while the seat looked alive.
- **Dangling-symlink containment substitution**: base/profile/runtime path
  validation tests `is_symlink()` directly — `Path.exists()` is false for
  dangling links, so existence-gated checks silently missed substitution.
- **Unsafe agy modes fail closed**: substrate-lane validation, review
  blockers, and shared-operator hardening residuals from the containment
  review arc.
- **agy identity-rejection test portability**: the unit test pins
  `containment=none` so Linux CI exercises the behavior under test instead
  of the macOS-only seatbelt backend.

## 0.6.18 — 2026-12-18

### Added

- **receipt/1 (mesh delivery receipts, Part A)**: mesh wake deliveries now
  write an append-only receipt journal (`delivered` at ingress,
  `turn_started` once a session takes the turn past every refusal gate,
  `turn_completed`/`turn_aborted` on the control paths — digest wakes fan
  out one row per carried message). Write failures are counted durably and
  never alter a turn: a monotonic `failure_seq` suppresses speculative
  close-out rows so queries degrade to `unknown` instead of false
  confirmed aborts.
- **Receipt query endpoints**: `POST /mesh/receipt` serves signed
  `latest`/`message_id` queries (401→429→400→unknown-before-403→200),
  `GET /mesh/receipt/status` reports store health, and `POST
  /mesh/receipt/clear-failures` clears the durable failure marker.
- **Startup reconcile**: on boot — strictly after the durable wake queue
  loads — `delivered` receipts with no backing wake and orphaned
  `turn_started` rows are closed as `turn_aborted`; DSN rows are exempt.
- **`mesh.receipt` config** (`enabled`, `receipts_dir`,
  `predecessor_block_max_age_s`, `query_timeout_s`,
  `rate_limit_per_minute`) propagated to the diploid-mesh MCP subprocess
  via `MESH_RECEIPT_*` env entries so the send-side predecessor block sees
  the same configuration.

## 0.6.17 — 2026-12-15

### Fixed

- **Manual-fold delivery recovery**: pending restoration markers now carry
  lifecycle truth (`pending` or `uncertain`), transition before the first
  post-fold engine invocation, and are consumed only after that invocation
  returns. Post-invocation failures fail closed with durable delivery
  receipts, ordinary continuation/rehydration suppression, and operator
  visibility instead of silently zero-delivering the restoration bundle.
- **Manual-fold operator recovery**: `/fold recover` re-arms a validated
  uncertain restoration exactly once with explicit operator judgment, while
  cancellation refuses to erase post-dispatch uncertainty. The HTTP `/fold`
  schema now accepts `recover`, and Telegram help documents the recovery
  action.

## 0.6.16 — 2026-12-12

### Added

- **Harness-managed manual-fold seam**: operators can archive the active
  session with `/fold`, write a deterministic restoration artifact under
  `sessions/<chat>/manual-folds/`, and inject that bundle exactly once into
  the first prompt of the fresh post-fold session. `/fold status` is read-only
  and `/fold cancel` clears only the pending injection; substrate `/compact`
  is not invoked.
- **Manual-fold control-plane inheritance**: the first post-fold session
  inherits the folded parent session's per-chat MCP enable/disable posture,
  skill enable/disable posture, and plugin overrides. MCP resolution unions
  current defaults with the parent's effective enabled set and then applies
  the parent's explicit disables; missing, mismatched, or non-folded parent
  metadata fails closed before pending-marker consumption or fresh-session
  creation.

- **Restart-continuation contract** for graceful service restarts:
  continuation-capable doors can carry either structured `intent.probes` or
  explicit `no_continuation`. The harness assigns provenance, nonce, and
  expiry; writes a dormant continuation wake before the restart drain commit
  point; reconciles it on boot; executes deterministic probes under harness
  ownership; serializes the runner per chat; writes terminal outcome evidence;
  and only then completes the wake.
- **Closed-set continuation probes**: `health_endpoint`, `service_active`,
  and `mcp_tools_loaded`. The MCP probe performs a bounded stdio
  `initialize`/`tools/list` handshake with rendered launch semantics rather
  than merely checking configuration.
- **Durable operator-report acceptance**: continuation reports are appended
  as machine-distinguishable `restart_continuation_report` chat events with
  write/flush/fsync completed before best-effort outbox or notifier delivery.
- **Structurally constrained report-formatting child**: continuation report
  formatting uses a dedicated `devin acp --agent-type summarizer` child with
  an empty MCP surface and isolated ephemeral XDG data/cache homes. Invalid
  construction, malformed output, or missing output escalates instead of
  silently substituting a normal tool-capable child.

### Changed

- Legacy operator restart calls that omit continuation metadata are recorded
  as `legacy_absent_normalized` no-continuation evidence. Agent-door omission
  uses `harness.restart_continuation_default_probes` when configured and
  otherwise refuses before the drain starts.
- Continuation intent is self-service only in this release: explicit intent
  for a non-self service refuses before drain as outside the current scope; legacy cross-service restarts without continuation may still proceed
  with honest legacy evidence.
- Caller-supplied continuation provenance is forbidden and recorded as
  schema/forgery refusal evidence.

### Fixed

- Continuation wake supersession, quarantine, and terminal-outcome evidence
  now carry fsync and recovery linkage so crash ambiguity is explicit rather
  than silently overwritten.

## 0.6.15 — 2026-10-23

### Added

- **Native Windows support** through a single `_compat` shim seam
  (5f3201a): every Unix-only API — `fcntl` locking, `AF_UNIX`,
  `pid_alive`, `safe_dir_name`, atomic replace, credentials
  discovery — sits behind one import so call sites stay
  platform-agnostic. `msvcrt.locking` locks a dedicated byte at
  `0x7FFF0000` so readers of lock-file payloads never block,
  `lockf(length=0)` raises loudly instead of silently locking the
  wrong region, and `test_compat.py` covers the contract POSIX-side
  (16a6165, d2addf6).

### Fixed

- **Telegram command args** now normalize smart-typography dashes
  (en/em/non-breaking/minus) at the start of each token to `--`
  (257be30). Mobile clients were turning `/model --in-place` into
  `—in-place`, an unrecognized flag that silently merged into the
  model name. Only the leading dash-run is remapped, so prose dashes
  in free-text args survive.

## 0.6.14 — 2026-10-22

### Added

- **macOS port**: the agent now runs native on darwin — launchd plists
  plus the G-A/B/C/D crossing gate probe (1e92014), the first two
  crossing fixes with launchd env sourcing (7e41bc4), and probe
  diagnostics that isolated the launchd-context LAN-TCP block
  (1b720fc). Graceful restart works on macOS and Windows through their
  service backends (0104b64), and cross-service restarts drain the
  release before re-entering (1c21a98).
- **Claims-ledger cron tools**: `ledger-lint` detects stale boot-ledger
  rows (39fa76b) and `open-items-lint` reconciles the durable-debts
  ledger against the world (242fb13); `chat_open_items.jsonl` makes the
  ledger durable so it survives the fold (481109c).
- **Typed recall routing**: `memory_recall` accepts a `kind` parameter
  restricting recall to a class (885f32b).
- **Declared-intensity pipeline** in shared personas AGENTS — every
  multi-step plan declares tier, gates, and bar at entry (4f1a7ed).

### Fixed

- **Per-persona `secrets.env` sourced before the shared one** in
  harness-run — persona-specific values were being shadowed (4940e2f).
- **`ENOTSOCK` probe results classified as stale** in acp-control
  (8813118).
- **Test socket bases pinned under `/tmp`** with `sun_path` fallback
  coverage — macOS `/var/folders` TMPDIR blew past the AF_UNIX limit
  (dec63b3).

### Docs

- **README Development section** documents the three-gate local verify
  ritual — ruff check, ruff format --check, pytest (cab66f7). Plus two
  ruff format sweeps (c73b378, ec03d23).


## 0.6.13 — 2026-09-27

### Added

- **Queued session ops**: `/new`, `/branch`, `/resume`, and in-place model
  switches sent while a turn is running now park as a `session_op` wake and
  replay via normal delivery once the chat idles — a typo no longer becomes
  a twenty-minute refusal maze. One parked op per chat; `/stop`, `/restart`,
  and `steer()` interrupts stay immediate.
- **Harness-written handoff stub at pressure folds**: `context/handoff.py`
  writes a `<!-- harness-handoff -->` `## next-self` block to
  `chat_self_state.md` at handoff-grant and at fold — carrying last intent,
  last side effect (from the continuity snapshot), and the arriving
  message. Refreshed across repeats, and never overwrites a model-authored
  `## next-self`: the stub is the floor, the pen is the ceiling. Gated by
  `harness.pressure_handoff_stub_enabled`.
- **Model-name probe at session start**: `session/new` and
  `session/resume`/`session/load` responses carry the ACP child's accepted
  model list in `configOptions`; when the configured model is missing a
  warning is logged and `session.model.unavailable` lands in the lifecycle
  log — a silent CLI model rename now warns at session start instead of
  killing a resume hours later.

### Fixed

- **`{chat_id}` substitution in `http_path` applies to POSTs too**.
- **Fresh session records tolerate `None` metrics**.
- **A fold discharges the daily append budget**: `count-appends` resets the
  day's bucket when the watched memory file shrinks — a compaction already
  paid its debt, so the pen keeps moving instead of nagging "over soft
  budget" until midnight.
- **Quiet tasks stay quiet; task wakes coalesce to a digest**: `delivery:
  silent` cron jobs enqueue no completion wake on a clean finish (failed /
  timed-out / partial outcomes still wake — a silent job dying is the
  monitor's job), and pending task-update wakes for the same plan merge
  into a single digest event.

## 0.6.12 — 2026-09-22

### Fixed

- **Wake-turn results no longer double-post after the grace window**: when a
  `WakeDisplayWorker` exits on the grace-miss path (the real `ChatResult`
  lands after the 30s `_RESULT_GRACE`), it leaves a per-chat tombstone
  carrying the finalized text, last-bubble content/id, and the
  `(session, turn)` key. `DeliveryWorker` then folds an identical late
  result (dropped), an extending one (delta edited into the last bubble,
  or sent standalone past 4096), and fails open on divergence — with
  `wake_tombstone_drop_total` / `fold_total` / `diverge_total` counters.
  Tombstones are consumed on match, cleared by a new `turn_started`, and
  in-memory only (a restart keeps today's fail-open behavior).
- **Stale reply-keyboards are swept passively**: the first markup-free send
  per chat piggybacks `remove_keyboard`, so fossil keyboards left by old
  `ask` blocks disappear without a boot-time notification flash; skipped
  while a pending `.ask.json` may still own the keyboard.
- A flaky wake-display test now waits for the worker's self-pop instead of
  racing it.

### Added

- **Real-wire ACP fixture capture**: `tests/capture_acp_updates.py` runs a
  live `devin acp` child and dumps every `session/update` payload to
  `tests/fixtures/acp_updates.jsonl`, replayed through `TurnStream` — so
  extraction is tested against wire truth, not guessed shapes. It already
  caught a fifth title-flap mode (`tool_call_update` chunks carrying no
  `title`/`kind` at all); the per-`toolCallId` title memory now covers all
  tools, not just command-derived ones.

### Removed

- The dead `build_reply_keyboard` helper.

## 0.6.11 — 2026-09-20

### Added

- **Tool-progress line in the streaming placeholder**: `GET /turn/{chat_id}`
  now exposes `last_side_effect` + `last_side_effect_at` from the active
  turn's breadcrumbs, and the long-poll wakes on side-effect transitions
  (notified only when the composed `title (status)` string changes, so
  progress-chunk duplicates don't spam wakes). While the streamed tail is
  empty, the placeholder renders `· exec: pytest (running)` instead of a
  bare `...` — on each distinct transition and in the heartbeat — kept out
  of the intermediate-commit accounting. `harness.telegram.tool_progress`
  (default `true`) gates it and is live-updatable via `/config telegram`.
  Applies to user turns and streamed wake turns alike.
- Tool titles/statuses are read from the top-level ACP `tool_call` /
  `tool_call_update` fields with a nested-content fallback; exec calls
  prefer the `rawInput` command over the opaque terminal-id title, and the
  composed title is remembered per `toolCallId` so later chunks that omit
  `rawInput`/`kind` keep the command title (`· execute: sleep 8 …`).

## 0.6.10 — 2026-09-20

### Added

- **Wake-driven turns stream live in Telegram**: the runtime emits a
  `turn_started` marker through the outbox when a non-silent wake turn begins,
  the poller's `DeliveryWorker` consumes it inline and registers a per-chat
  `WakeDisplayWorker`, which posts `...` eagerly at T+0 and streams the
  partial reply into it (same `StreamDisplay` machinery as user turns),
  finalizing once when the real `ChatResult` arrives. Hard 45-minute cap;
  gated by `harness.telegram.wake_stream` (default `true`) and
  `notifications.outbox_delivery` for the marker.
- **Typing presence for wake turns**: `RuntimeTyping` fires for the whole
  duration of any wake-driven turn (including silent wakes, which get typing
  but no streamed display), so cron/self-wake turns show activity instead of
  looking dead.
- **Telegram "/" command menu**: `_sync_bot_menu()` pushes all registered
  commands with descriptions via `setMyCommands` at poller start, overwriting
  the whole menu each boot so it self-heals as commands evolve. Command names
  are filtered through Telegram's legal alphabet before posting — a future
  illegal name degrades to "absent from menu" instead of a rejected sync — and
  a Telegram failure warns without blocking the poller. Gated by
  `harness.telegram.bot_menu` (default `true`).
- **Agent-authored plans**: `Plan.origin` (`"system"` | `"agent"`)
  distinguishes self-authored plans, threaded through `create_plan` and
  surfaced on `PlanResponse`; `POST /plan/task/fail` exposes the previously
  unreachable `fail_task` path, mirroring `plan_task_done` with an
  already-failed guard. Prepares the diploid-harness MCP plan tools; the
  create side defaults task type to `noop` since `start_task` executes.

### Changed

- **Renamed `/graceful-restart` → `/graceful_restart`** (Telegram command).
  Telegram menu names allow only lowercase letters, digits, and underscores,
  so the hyphenated form could not be advertised. The HTTP route
  `POST /graceful-restart` is unchanged; no alias is retained.
- Outbox responses now carry `kind` (`"result"` default; `"turn_started"`
  markers arrive with `result: null` and are skipped harmlessly by older
  consumers) and `ChatResult.transient` marks interim items (outbox heartbeat
  nudges, mesh floats, restart/subagent notices).

### Fixed

- Transient outbox items no longer finalize a wake-turn stream: a heartbeat
  nudge arriving while a wake turn was still thinking was routed to
  `WakeDisplayWorker.finish()`, killing the placeholder before the real reply
  and causing a later double-post. Transients are now delivered standalone.
- Wake-turn typing now starts inside the `try` that owns cleanup, so a turn
  dying before the typing loop cannot leave the typing task orphaned.
- The placeholder-cleanup sweep no longer picks up a chat's `.board.json`
  tracking record as if it were a stale placeholder.

## 0.6.9 — 2026-09-19

### Added

- **Live per-chat task board in Telegram**: when a chat has a plan, a single
  message renders the task list — `☐` pending, `◐` running, `☑` done,
  `◑` incomplete, `✗` failed, `⊘` cancelled — and edits itself in place on
  every transition instead of sending a notification per change. Subagent
  work flows through `PlanManager`, so dispatches render on the board too.
  - `PlanManager.on_change` fires once per successful mutator,
    post-transaction, with callback exceptions logged and swallowed —
    subscribers re-enter the manager for selection without deadlock.
  - `RuntimeTaskBoard` debounces bursts on a dedicated thread (~1s
    coalesce) with a hard per-chat floor of
    `telegram.min_edit_message_interval` (2s) — the only rate control on
    the notifier path, which bypasses the poller's throttle.
  - `TelegramNotifier.update_task_board` sends on first render and edits
    thereafter; the board id persists in `{chat_id}.board.json` beside the
    ask placeholders so it survives restarts; a deleted board (Telegram 400
    "message to edit not found") resends and re-keys. Terminal plans freeze
    as a receipt and reopen when a new plan appears.
  - Plain-text render (no parse_mode), >12 tasks folds the done tail,
    names truncate at 60 chars, `chat_id=None` plans never render.
  - Gate: `harness.telegram.task_board` (default `true`); the board only
    exists when a chat actually has a plan, so default-on stays quiet.
  - `Notifier.update_task_board` ABC default returns `False` — non-Telegram
    backends (webhook, noop) get the feature-free path for free.

## 0.6.8 — 2026-09-19

A full review-and-hardening pass over the runtime: every finding was
shipped, ruled, or shelved. Highlights below; the full review document is
kept out-of-tree.

### Security

- **HTTP ingress is now fully gated**: when `HARNESS_API_KEY` is configured,
  every endpoint requires `X-API-Key` — including all read-only `GET`s
  (`/config`, `/outbox`, `/runtime/status`, `/plan/*`, `/plugins/{chat_id}`,
  …) and Telegram `POST /webhook`, which were previously open. Comparison is
  constant-time (`hmac.compare_digest`). `GET /health` stays open for uptime
  probes; the signed mesh receivers keep envelope auth.
- **Structural secret redaction in `GET /config`**: any field whose name ends
  in `token`, `api_key`, `_key`, `secret`, or `password` is masked at any
  depth — plugin config credentials previously shipped verbatim.

### Added

- `POST /timer/self` — the agent-facing wake door: the `self_wake_enabled`
  toggle and self-wake budgets always apply regardless of the requested
  reason, which is normalized under the `self_wake` budget prefix.
  `POST /timer` remains the operator door.
- `GET /health` now returns `pending_restart` — when a graceful restart is
  draining or deferred, it reports `service`, `reason`, `chat_id`,
  `draining_since`, and live `active_turns`/`session_ops_pending` (a bare
  drain reports `{"draining": true}`), instead of being visible only in logs.
- `TaskStatus.INCOMPLETE` — a distinct terminal status for tasks that
  finished partial, cancelled, or timed out, instead of lying `DONE`.
  Dependencies treat `DONE | INCOMPLETE` as satisfied.
- `harness.cron.trigger_allowed_roots` — an operator allowlist of extra
  filesystem roots a `file` trigger may watch, for persona AND global jobs.
  Opens shared spaces outside the persona/session confinement (e.g. a
  shared common-room directory on a shared mount) without weakening
  the per-job path confinement — `.resolve()` checks still apply and
  escaping jobs are still dropped with a warning.
- Cron self-write tools (`count-appends`, `guarded-digest`) and richer
  body-trigger fields for persona-authored cron jobs.

### Changed

- `/health` reports the ACP component as `status: idle` (healthy) when the
  lazily-started transport simply has not run yet — a fresh instance no
  longer reports `acp: error`/degraded until its first turn. Started-then-
  unhealthy still reports `error`.
- `plugin_health` is read-only: unstarted plugins report `not_started`
  instead of being instantiated by a health probe.
- Plugin rollback now names the per-chat overrides that mask restored global
  state instead of reporting a clean rollback that did not take effect.
- Telegram: TTS synthesis runs outside the per-chat send lock and is bounded
  (idle-evicted Piper voices); the reply placeholder is sent before
  attachment ingest so large uploads no longer delay the visible ack;
  ask keyboards bind to the final chunk; empty outbox polls back off
  interruptibly instead of a 10s sleep; thread-local Telegram clients are
  closed and the poller no longer calls `logging.basicConfig` at import.
- Per-turn repeated work reduced: Hindsight flush moved off the spool lock,
  Hindsight health is TTL-cached, transcript recall parses a bounded tail,
  skill scanning is memoized per prompt build (`scan_scope`).
- Cron turn budgets bill at delivery, not at enqueue.
- `AgentRuntime`'s component surface is now honestly named: the session-store
  contract and cross-component reaches that were de-facto public are public
  API (`ChatSessionStore.states`, `active_record`, `append_record`, …;
  `RuntimeAPI.float_mesh_to_telegram`).

### Removed

- Dead config knobs `hard_cap` and `webhook_port` — they were never read.

### Fixed

- Graceful restarts verify the `systemd-run` spawn and notify the requester
  when a scheduled restart fails or never fires (the drain reopens instead of
  the service silently refusing new turns forever).
- Pending-question `*.ask.json` files are no longer eaten by the
  placeholder-orphan sweep.
- `WorkerPool.resize()` can no longer resurrect a shut-down pool.
- The deepest `WAKE_TRIM` tier is real, with a last-resort sweep that still
  preserves required prompt slots.
- `DispatchStore` growth is bounded (terminal eviction).
- `append_system_note` items are actually spooled to Hindsight.
- Corrupt session-store lines are skipped again after the
  `SessionRecord.from_dict` refactor (missing fields raise `TypeError`, now
  caught alongside `KeyError`).
- Assorted correctness micros: `record_mesh_message` is lock-protected,
  `status()` reads the record under one lock, continuation triggers
  normalize punctuation, the stream wait cap derives from the heartbeat
  interval, `synthesize_bounded` returns its synthesized path.

### Development

- The test suite runs under pytest-xdist by default (`-n auto` in addopts,
  ~4.5 min vs ~15 min serial). `ControlListener` honors `DIPLOID_CONTROL_DIR`
  for the control-socket base so parallel tests bind isolated namespaces —
  production keeps the stable per-service path. `-n 0` forces serial.
- Boilerplate collapsed into tables: parameterized Telegram commands, the
  `/{section}/config` endpoint pairs, the 47 plugin hook delegates, and the
  outbox-result coercion path.

## 0.6.7 — 2026-09-15

### Added

- Telegram outbound files: a fenced ` ```file ` block in a reply uploads a
  file from the chat workspace — first line is the path (workspace-relative
  or absolute under it), remaining lines become the caption. The method is
  chosen by extension (`sendPhoto`/`sendAnimation`/`sendVideo`/`sendDocument`).
  Paths must resolve inside `<sessions_root>/<chat_id>/` and stay under
  `attachments_max_bytes`; missing, escaping, oversized, or failed uploads
  fall back to a `[file] <path>` text line with the caption, and the block is
  always stripped from the message. Documented in `personas/shared/AGENTS.md`.
- Telegram TTS: a fenced ` ```say ` block in a reply is synthesized and sent
  as a voice note (`sendVoice` for ogg/opus, `sendAudio` otherwise).
  `harness.telegram.tts_provider` selects `none` (default), `piper`
  (`piper-tts` + a voice `.onnx` at `tts_model_path`, wav → `ffmpeg` → ogg,
  model cached), or `command` (text on stdin → audio on stdout — the
  host-bridge escape hatch). Blocks longer than `tts_max_chars` (800) and
  failures fall back to a `[say] ...` text line; the block is always stripped
  from the text message, and a say-only reply clears the streaming
  placeholder. The contract is documented for personas in
  `personas/shared/AGENTS.md`.
- Telegram STT: `voice`, `audio`, and `video_note` attachments can be
  transcribed at ingest — `harness.telegram.stt_provider` selects
  `none` (default), `faster-whisper` (optional package, one cached
  `WhisperModel` per `stt_model` size, CPU int8), or `command` (runs
  `stt_command <file>`, stdout is the transcript, 60s timeout). The transcript
  rides the message annotation as `[transcript: "..."]`; failures annotate
  `[transcript unavailable]` and keep the file. Also fixes the standalone
  poller entrypoint never threading the `attachments_*` fields through
  `TelegramPoller`'s kwargs — they were unreachable from YAML.

## 0.6.6 — 2026-09-14

### Added

- Telegram attachments: messages carrying a photo, document, voice, video,
  video note, sticker, or animation are now downloaded on the turn worker via
  `getFile` + the file endpoint into the chat's ACP workspace at
  `<sessions_root>/<chat_id>/inbox/<message_id>-<name>`, and the prompt is
  annotated `[attachment saved: inbox/<name> (kind[, mime])]` — a captionless
  attachment's annotation is the whole message text. Filenames are sanitized
  to one path segment; `harness.telegram.attachments_max_bytes` (default
  20 MB, the Bot API ceiling) is enforced on the declared size and the
  streamed body, with partial downloads removed; failures annotate
  `[attachment could not be saved: ...]` instead of dropping the message.
  `harness.telegram.attachments_enabled: false` restores media-ignoring
  behavior, and `attachments_dirname` renames the subfolder. Because the
  inbox sits inside the session dir, a `session:` cron `file` trigger can
  watch it.

## 0.6.5 — 2026-09-14

### Added

- Cron Wave C: `trigger:` jobs — event-driven siblings of `schedule:` on
  the same registry. `trigger.type: file` watches a path's mtime (first
  sight adopts without firing; a change inside `cooldown_seconds` stays
  pending and collapses a burst into one fire; deletion is not an edge,
  recreation is a change). `trigger.type: body` edge-fires when `field op
  value` in the owning chat's `chat_body_state.json` goes false→true
  (held-true does not refire; clearing re-arms; missing/malformed state
  evaluates false). File paths are confined: `session:<rel>` resolves
  under the owning chat's session dir, other relative paths under the
  persona root, and absolute paths must land under an allowed root —
  operator-global files may also reach under `$HOME`. Cooldowns default
  to `min_interval_seconds` and an explicit value below the floor drops
  the job. Trigger jobs share the registry, `cron_state.jsonl`
  persistence (`trigger_seen_mtime`/`trigger_fired_at`/`trigger_held`),
  overlap policy, failure/auto-disable, `POST /cron/<id>/run`, and all
  delivery modes; `GET /cron` and `harness_cron_list` expose `trigger`
  and `trigger_state`. A trigger-spec hot edit re-bootstraps the
  observation state (the cooldown anchor survives, so an edit can't buy a
  fire inside the old window); the phantom prompt carries a `Trigger:`
  line. Cooldown gates edge consumption, not just firing, so a queued
  re-fire can never chain fire-on-completion.
- Cron Wave B: `delivery: turn` now validates and enqueues a wake
  (`reason=cron:<id>`, `payload.user_message` = status + summary) that opens
  a real turn on the owning chat. Turn deliveries share the self-wake
  budgets — a full pending queue or an exhausted
  `harness.cron.turn_delivery_max_per_day` degrades to file delivery
  (`delivery_result: turn_suppressed: <why>` in `.last`); a recent arm only
  defers the wake. `POST /cron/<id>/run` fires a job immediately (API-key
  door; ignores `enabled`/auto-`disabled`, a successful manual run
  re-enables, `409` while in flight, schedule not consumed).
  `harness_cron_list` (diploid-plugins `diploid-harness` MCP tool) renders
  `GET /cron` for the agent; there is deliberately no agent-facing run tool.
  Hot-edit rules: a run belongs to the spec that fired it (`fired_spec` /
  `fired_chat_id` persisted at materialize, restart-proof through
  `_reconcile_running`); a schedule edit reseeds the next fire — on the
  reload tick for idle jobs, at finalize for in-flight runs; a job deleted
  mid-run still delivers under its firing spec, then its state row drops.
- Agent-initiated restart governance: the ACP control-socket restart channel
  (and the new `harness_restart` `diploid-harness` MCP tool) now converge on a
  policy gate in `RuntimeRestart._on_service_restart` — the authorship
  plugin's `restart_enabled` toggle must be on, a non-empty `reason` is
  required, and the target unit must be in `harness.restart_allowed_units`
  (empty = the persona's own `<name>.service`). Rejections are
  incident-recorded (`phase="agent_restart_gate"`); accepted restarts enqueue
  an operator notice to `harness.mesh.fallback_chat_id`. The socket ack now
  carries the gate's status (`scheduled` / `cooldown` / `rejected: <why>`).
  Operator doors (`POST /graceful-restart`, Telegram `/graceful-restart`)
  bypass the gate. Task-spawned ACP children (subagents, cron phantoms) are
  built with `service_name=None`, so their `DIPLOID_CONTROL_SOCKET` points at
  an unbound dead end — they cannot reach the restart channel at all.
- Control-socket capability token: each `ControlListener` generates a per-boot
  `DIPLOID_CONTROL_TOKEN` (in-memory only) and rejects `restart_service`
  requests without it. The token reaches children only through the baked env,
  so a same-uid process that can connect to a peer's socket still cannot
  restart it — closing the confused-deputy residual. In-process listeners that
  share the stable path adopt the owner's token via a module registry; a
  passenger that later binds regenerates. `control_ping` probes stay
  token-free. The sandbox `systemctl` shim and `harness_restart` both send the
  token; token-less legacy children fail closed until their transport re-bakes.

## 0.6.4 — 2026-09-14

### Added

- Declarative cron scheduler (`harness.cron`): `config/crons.yaml` (operator)
  and `<persona>/crons.yaml` (agent-authored, gated by the authorship
  `cron_enabled` toggle) declare recurring jobs — `script` subprocess or
  `llm` phantom (fresh isolated ACP child, persona files + promoted pocket,
  empty MCP list) materialized into the TaskEngine through a standing
  `__cron__` plan. `CronService` ticks on its own thread, reloads files on
  mtime with last-good fallback, keeps `cron_state.jsonl` (overlap,
  catchup-once, consecutive-failure auto-disable), and writes
  `sessions/<chat>/cron/` result files. `delivery: silent|digest` in Wave A
  (`turn` rejected until Wave B); `GET /cron` exposes merged jobs + state.
  See `docs/cron.md`. New dependency: `croniter>=6.2.4,<7`.
- Post-review cron fixes: `cron`/`at_daily` schedules now evaluate in local
  wall-clock time (croniter was fed a float/naive base, which it treats as
  UTC); `.last` result files carry `delivery` so the digest slot can honor
  `silent` (auto-disabled jobs still surface); `_finalize` is idempotent
  against the event/reconcile race; a failed `start_task` no longer leaves
  an orphaned READY task; `min_interval` checks the minimum gap across the
  next several fires; read-only state transactions no longer rewrite
  `cron_state.jsonl`; jobs with no resolvable `chat_id` drop with a warning
  instead of crashing the tick.
- Pre-pressure handoff turn: when the proactive context-pressure check would
  force a fresh session, `harness.pressure_handoff_enabled` (default `true`)
  first grants one bounded turn on the live session so the agent can author
  its own handoff state while it still holds full context. One-shot per
  session via `SessionRecord.pressure_handoff_done`.
- Agent self-armed wakes: `POST /timer` accepts `reason=self_wake*`, gated by
  the authorship `self_wake_enabled` toggle (403 when off) and budget-limited
  by `timer.self_wake_max_pending` / `self_wake_min_interval_seconds` /
  `self_wake_max_delay_seconds` (429/422). `GET /timer/pending` lists armed
  events and `POST /timer/cancel` retracts one (`WakeQueue.cancel_event`);
  armed wakes fire through the existing `TimerService → timer.fired → wake`
  path. Companion `harness_self_wake`/`_list`/`_cancel` MCP tools live in
  diploid-plugins.
- `cron` prompt slot: the `diploid_plugins.cron` plugin renders bounded
  last-run lines from `sessions/<chat>/cron/*.last` for `delivery: digest`
  jobs, plus `service.last` reload warnings.

## 0.6.3 — 2026-09-14

### Added

- In-place ACP model switching: `/model --in-place <name>` and
  `POST /switch-model` with `"in_place": true` change the model on the live
  session via `session/set_config_option`, keeping the session id and context.
- `SessionRecord.disabled_mcp_servers` overlay: `/mcp disable` of a default
  server now persists across `/new`, `/branch`, and implicit session
  boundaries instead of being silently reverted by the defaults union.
- `harness.memory` speaker-identity config (`retain_user_prefix`,
  `retain_assistant_prefix`, `retain_context`) so retained transcripts carry
  real speaker names for Hindsight fact attribution.
- `hindsight.observation_scope` (`"chat"` / `"shared"`) mapped onto the
  `observation_scopes` retain field so consolidated observations stay visible
  to the chat-tagged recall filter.

### Changed

- ACP resume fast path: model drift is absorbed by resume's config re-apply
  and MCP drift by a transport-restart resync; only skill drift or a previous
  `timeout` stop forces `session/new`. Live-session MCP drift triggers a
  resync `resume_session` before the next prompt (normal turns and dispatch
  continuations).
- Resumed ACP sessions no longer re-inject the short-term transcript tail —
  the resumed session already holds those turns.
- Memory backend protocol formalized: `MemoryBackend.file_store()` replaces
  `isinstance` checks for discovering the file store.
- Runtime collaborators now take explicit dependencies (`RuntimeState`,
  `RuntimeIngress`, `RuntimeLifecycle`, `RuntimeRestart` extracted;
  `RuntimeComponent` service-locator base removed; `ContextBuilder`
  wake/pressure/anchor collaborators and `PluginHooks` dispatch split out;
  `AcpCallbackPump` extracted from `AcpTransport`).

### Fixed

- `session_alive` probe is consistency-gated, and deliberate session
  boundaries set `allow_resume=False`, so a transient `session/new` failure
  can no longer resurrect an archived session.
- Callback-pump generation handoff hardened: a stale pump or orphaned prompt
  can no longer misroute updates into the next transport generation.
- `memory_mcp` harness-call timeout raised to 150 s so `memory_recall` on a
  large Hindsight bank (~35–40 s server-side) no longer times out at 30 s.
- `/config telegram` in the two-process deployment now routes through
  `PATCH /config` instead of the nonexistent `/telegram/config` route, and the
  reply notes that poller-side settings apply on poller restart.

### Removed

- `MemoryManager.promote_to_persona` / `PromotedMemory.promote_to_persona` —
  dead code superseded by the per-chat `chat_PROMOTED.md` pocket; persona
  `MEMORY.md` files are now read-only to the harness.

## 0.6.1 — 2026-09-10

### Summary

Documentation and continuity release. README and GitHub Pages are updated to
reflect the `bridge`/`SURFACE` handoff and the `body`/`felt` state layer, the
Hindsight API contract page is restored, and the built-in plugin list in the
docs is now complete.

### Added

- `docs/hindsight-api-contract.md` describing the Hindsight retain/recall/stats
  HTTP contract.
- README callouts for the BRIDGE/SURFACE handoff and the body/felt state layer.

### Changed

- `docs/state.md` now lists all built-in plugins from `diploid-plugins`
  (`body`, `bridge`, `continuity`, `curriculum`, `identity`,
  `persistent_memory`, `planner`, `self_management`, `self_state`,
  `working_memory`).
- `docs/index.md` one-sentence summary mentions bridge/SURFACE and body/felt.

## 0.6.0 — 2026-09-09

### Summary
Continuity and context-pressure release. The harness resumes stale ACP sessions
with `session/resume`/`session/load` (bounded budgets, jittered retries),
restores interrupted-turn intent into rehydrated prompts, and keeps turn
numbering monotonic across kills and restarts. Fresh-session prompts are sized
with live token calibration and tiered compact assembly, and graceful service
restarts now drain in-flight turns instead of cutting them off.

### Added
- ACP continuity waves 1–7: resume-by-default stale-session recovery,
  `acp_resume_timeout` / `acp_resume_after_restart_timeout` budgets, resume/load
  retries with jitter, per-prompt lifecycle telemetry in `acp-lifecycle.jsonl`,
  and `/status` resume counters.
- Tiered compact prompt assembly for fresh sessions (`prompt_blocks`
  allowlist/denylist), a real recent-turns tail, and a capped recall escape
  hatch in `fresh` compact mode.
- Live chars-per-token calibration from first-turn prompt metrics.
- Interrupted-turn anchoring: `current_intent` / `last_side_effect` from
  `chat_active_turn.json` / `chat_interrupted_turn.json` feed the protected
  continuation slot of rehydrated prompts, with a disk fallback when the
  in-process turn is gone.
- Monotonic turn numbering via `SessionRecord.pending_turn_number`.
- Global `DeliveryWorker` consuming the per-chat `ChatResult` outbox so wake,
  mesh, dispatch, and subagent completions reach Telegram.
- Mesh session chat mapping (`/mesh/chat-map`) and Telegram fallback routing.
- Full skill content injection when the user message matches a skill trigger.
- Promoted-pocket content-level dedup, auto-population, and
  `record_system_note`; trimmed chat-memory blocks point at the archive file.
- Hindsight retain bundles several turns per document and keeps only the
  post-tool final segment of each reply.
- Hard-timeout auto-resend (`acp_timeout_auto_resend`) with transcript marking.
- Kill-and-resume smoke test exercising the interrupted-turn path.
- Per-call ACP timeout plumbing for background calls (summaries, subagents,
  session resume).

### Changed
- Plugin `reload` deep-hot-swaps package-based plugins (all already-imported
  submodules, deepest-first) before dropping instances; a broken reload keeps
  the old plugin running.
- Plugin/body-state snapshots no longer roll back newer live files on restore.
- `/stop` cancels the live ACP session instead of a stale recorded one.
- Prompt updates are bounded (256 entries) and the prompt-callback queue is
  bounded (2048) with drop-oldest + telemetry instead of backpressure.
- Graceful restart resolves the correct persona unit instead of a hardcoded
  name, and external `systemctl restart` drains active turns first.
- The ACP transport restarts after a prompt hard timeout, and the watchdog no
  longer kills replacement transports mid-recovery.
- Telegram intermediate messages show only the uncommitted tail; streamed
  thoughts ship as multi-part messages before the final reply; TurnWorker wakes
  at the intermediate idle deadline so tool-call gaps split cleanly.

## 0.5.0 — 2026-08-30

### Summary
Hardened ACP transport handling and stale-session recovery. The harness now
classifies ACP errors, rehydrates stale sessions without restarting the transport
when possible, and avoids tight kill/restart loops with a restart backoff. It also
queues user messages when a chat is busy instead of returning an error.

### Added
- Typed ACP exceptions: `AcpError`, `AcpTransportError`, `AcpSessionStaleError`,
  `AcpModelError`, `AcpMcpError`, plus an ACP JSON-RPC error classifier.
- `acp_max_restarts` and `acp_restart_backoff_window` config to rate-limit ACP
  transport restarts.
- `last_stdout_at` transport-death fallback in the ACP prompt watchdog.
- `user_request` wake queueing in `AgentRuntime.process` when a chat is busy.
- Dispatch/wake payload plumbing (`model`, `reply_to`, `notify`) through
  `AgentRuntime.wake`.

### Changed
- `AcpClient` now writes the active MCP server list to an isolated
  `mcp_config.json` and passes `mcpServers: []` to `session/new`, matching
  `devin acp` 3000.6.7+ behavior.
- Stale-session rehydration in `TurnController` now reuses the existing ACP
  transport and only restarts on a transport failure or after a second stale
  failure from the new session.
- Unrecoverable ACP configuration errors now return a graceful `ChatResult` and
  set `last_stop_reason = "error"` instead of crashing the harness subprocess.

## 0.4.0 — 2026-08-26

### Summary
Rebranded the project from `acp-fleet-harness` to `diploid-agent`. All code
imports, package names, systemd units, probes, MCP server prefixes, and
internal config keys now use `diploid_agent` / `diploid`. The engine provider
is now `diploid`; the real binary path still defaults to `~/.local/bin/devin`.

### Added
- Telegram `intermediate_messages` mode: when a streamed reply pauses after a
  complete sentence (usually while a tool runs), the current placeholder is
  committed as a sent message and a fresh placeholder is started below it. This
  prevents pre-tool and post-tool text from mashing into one confusing edited
  message. Configurable via `intermediate_messages`, `intermediate_idle`, and
  `intermediate_min_chars` under `harness.telegram`.

### Changed
- Raised `harness.memory.max_chat_memory_chars` to 16384 and
  `harness.memory.max_short_term_chars` to 6144 in `config/harness.yaml` to give
  long conversations more headroom.

## 0.3.0 — 2026-08-25

### Summary
Rebranded package and repository from `devin-fleet-harness` to
`acp-fleet-harness`. The source package, imports, tests, systemd units, and
example config all use `acp_fleet_harness`. This is a naming-only change: the
harness still spawns `devin acp` by default, but the project identity is now
independent.

## 0.2.0 — 2026-08-25

### Summary
Sanitized public release. The full historical master was squashed and cleaned to
remove private persona content, sensitive persona plugin prototypes, and internal
project references.

### What stayed public
- Generic ACP harness runtime, HTTP/Telegram transports, and plugin framework.
- Per-chat state plugins: auto-continue, continuity, curriculum, identity,
  persistent memory, planner, working memory.
- Plan/task engine, wake/dispatch queue, live config updates, and metrics.
- Example public persona (`personas/language-teacher`) and shared skills.
- `test-pilot` fixture and full test suite.

### What was moved to the private persona repository
- Private persona memory files.
- Sensitive persona plugin.
- Mesh/identity skeleton.
- Persona migration tooling.

### Removed from history
- Personal names, internal fleet names, private IP addresses, and old
  private persona identifiers.
