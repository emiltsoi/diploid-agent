# Operator permission control-plane validation matrix

This is the durable T8 validation artifact for the v3 operator-permission
control-plane design. It maps every design §8 row to exact mechanical evidence
or an explicit residual. All evidence is local and fake-seamed: no real
Telegram, live agy, production state, secrets, transcripts, enablement, deploy,
restart, or startup reconciliation is part of this validation.

Scope reminder: the validated claim is narrow — compliant agy exact-read
permission requests can be operator-approved once through Telegram with audit
and fail-closed semantics. This is not hard containment, not a proof that a
noncompliant child cannot read files, and not write/shell/MCP/network
mediation. Exact-path evidence is also time-of-check/time-of-use bounded:
canonical resolution and operator display happen before the child performs the
read, so a host-local symlink race can change what the original path resolves
to. This lane mediates cooperative permission requests; it is not a
host-compromise boundary.

## Protected-path implementation table

The enforcement point is `AgySubstrateProfile.assess_permission` in
`src/diploid_agent/acp_client/substrate.py`: the candidate path is canonicalized
first and `_protected_permission_path` runs before dynamic eligibility. The
implementing symbols are `_PROTECTED_EXACT_BASENAMES`,
`_PROTECTED_KEY_EXTENSIONS`, `_PROTECTED_CREDENTIAL_NAME_MARKERS`,
`_operator_home_for_protected_paths`, `_baseline_protected_permission_path`,
and `_protected_permission_path`. The implementation table is:

| Design class | Implementation evidence | Direct mechanical evidence |
|---|---|---|
| env-family filenames anywhere | exact `.env` and `secrets.env` basenames, any `.env.` prefix, and any `secrets-` prefix ending in `.env` | implementation-table source evidence; enforcement reachability is proven by `tests/test_acp_operator_permission_bridge.py::test_assessment_protected_paths_are_hard_denied` |
| exact credential/config basenames anywhere | case/Unicode-folded exact basenames `.git-credentials`, `.netrc`, `.npmrc`, `auth.json`, `cookies`, `credentials.toml`, `login data`, `token.json`, `tokens.json`, and `web data` | implementation-table source evidence; broad anywhere matching is deliberately conservative |
| key-material and keychain suffixes anywhere | `.pem`, `.key`, `.p12`, `.pfx`, `.kdbx`, `.asc`, `.keychain`, and `.keychain-db` | `tests/test_acp_operator_permission_bridge.py::test_assessment_key_material_extensions_are_hard_denied` parametrizes the six design-required key-material extensions; keychain suffixes are implementation-table source evidence |
| operator-home credential roots | operator-home `.ssh`, `.gnupg`, `.aws`, `.azure`, `.config/gcloud`, `.config/google`, `.config/gh`, `.docker`, `.kube`, and `Library/Keychains` roots | implementation-table source evidence; post-resolution enforcement ordering is directly tested below |
| operator-home Claude state file | exact/aliased operator-home `.claude.json` | implementation-table source evidence |
| credential-store subtrees | within operator-home `.devin`, `.hermes`, `.claude`, `.codeium`, `.windsurf`, `.agy`, or `.antigravity`: basenames containing `auth`, `credential`, `secret`, or `token`, plus exact `config.json`, `config.yaml`, `config.yml`, or `hosts.yml` | implementation-table source evidence; deliberately conservative and not a complete secrets taxonomy |
| unavailable operator-home boundary | if operator home cannot be established, every candidate is treated as protected because the baseline protected-set evidence is incomplete | implementation-table fail-closed source evidence |
| malformed configured protected entry | any configured entry that cannot be expanded/resolved makes the candidate protected rather than dropping uncertain boundary evidence | implementation-table fail-closed source evidence |
| explicit operator-configured protected paths | each configured entry is expanded/resolved and matched by exact alias or within-root path comparison | `tests/test_acp_operator_permission_bridge.py::test_assessment_protected_paths_are_hard_denied` proves a target under a configured protected root is `protected_deny` |

Post-resolution ordering is directly tested by
`tests/test_acp_operator_permission_bridge.py::test_symlink_to_explicit_protected_target_hard_denies`
and `::test_assessment_trailing_space_symlink_uses_exact_protected_target`: both
use an ordinary/non-normalized spelling whose canonical target enters the
protected set and assert `protected_deny`. Hardlink uncertainty is fail-closed in
`::test_assessment_outside_hardlink_to_protected_root_is_not_dynamic` and
`::test_assessment_unavailable_link_count_hard_denies_dynamic`.

## Advisory adjudications

### Bounded HTTP decision application/threadpool behavior

Accepted availability residual, deliberately not “fixed” with a timeout.
`POST /permissions/decisions` currently uses Starlette `run_in_threadpool` and
`OperatorPermissionCoordinator.apply_decision` then waits until the serialized
coordinator worker returns the authoritative result. A client-side or HTTP-side
deadline would not cancel an already enqueued `_DecisionCommand` and could not
know whether durable `decision_accepted` had committed before the deadline.
Returning `unavailable` while that queued decision later applies would be false
evidence, so no such timeout was implemented.

Clean cancellation would require race-free command identity/revocation semantics
before worker pickup, distinct handling after pickup/commit has started, and a
redesign of the coordinator command lifecycle. That is outside the scoped T8
hardening bar. The accepted v1 residual is therefore an availability risk only:
a slow or wedged audit/channel operation can backlog authoritative decision
commands and consume Starlette threadpool workers for authenticated decision
posts. It does not create authority, bypass exact binding, mint a persistent
grant, or turn a timeout into approval; authority remains serialized and
fail-closed. Strict authentication, malformed-body rejection, the 16 KiB body
cap, pending caps, and coordinator serialization bound other parts of the risk
but do not remove this threadpool availability residual.

### Embedded `TelegramTransport` construction path

Adjudicated as no production-relevant embedded construction path in this
repository. Mechanical inspection finds `TelegramTransport(...)` constructed
only in `tests/test_telegram_poll.py::test_telegram_transport_stop_stops_global_delivery_and_wake_displays`;
the production entrypoint is `src/diploid_agent/transport/telegram/transport.py::main`,
which constructs `TelegramPoller` directly and passes the exact merged
`config.harness.operator_permissions` object.
`tests/test_telegram_poll.py::test_telegram_main_passes_exact_operator_permissions_object`
proves that object identity. The re-export in
`src/diploid_agent/telegram_poll.py` leads to the same `main` entrypoint.

If an embedding caller manually constructs `TelegramTransport` without supplying
operator config, omission fails closed: `_operator_permissions` is absent, the
poller treats permission namespace input as unknown, and never posts a decision.
`tests/test_telegram_poll.py::test_permission_disabled_or_nontelegram_backend_consumes_unknown_without_post`
covers disabled, wrong-backend, and missing-config shapes. Therefore no embedded
production wiring is required for v1, and the CLI poller path is sufficient.

### Shutdown critical-path armor

Implemented, not deferred. `RuntimeLifecycle.shutdown` keeps engine close and
operator-permission shutdown in a `finally` critical section via
`_shutdown_engine_and_operator_permissions`, preserving the required order:
engine/transport invalidation before coordinator shutdown and adapter close.
`tests/test_operator_permission_http_runtime.py::test_runtime_shutdown_critical_permission_path_survives_pre_engine_failure`
injects a pre-engine plugin shutdown failure and proves `engine_close` then
`coordinator_shutdown` still execute. Existing ordering coverage in
`::test_runtime_shutdown_enqueues_transport_invalidation_before_coordinator_shutdown`
and `::test_adapter_client_closes_after_coordinator_shutdown` remains intact.

## Design §8 validation rows

### 1. Canonical read assessment — covered

- `tests/test_acp_operator_permission_bridge.py::test_assessment_dynamic_only_for_exact_literal_allow_once_read`
  proves the positive exact-read shape, canonical path, literal `allow_once`
  option id, and `reject_once` option id.
- `::test_real_subprocess_exact_read_permission_round_trip_and_deny` uses an
  aliased `..` requested spelling and asserts the snapshot preserves the exact
  requested spelling while exposing the resolved canonical target.
- `::test_assessment_path_evidence_error_matrix_fail_closed` exhausts the
  implemented malformed rawInput/location branches: non-mapping rawInput,
  missing/null/empty/relative path values, non-list locations, malformed
  location entries, missing evidence, and conflicting evidence within rawInput,
  across rawInput/location, and across multiple locations.
- `::test_assessment_missing_conflicting_directory_and_special_file_fail_closed`
  covers missing path evidence, rawInput/location conflict, directories, and a
  FIFO/special file.
- `::test_assessment_certainly_nonexistent_target_is_dynamic_toctou_boundary`
  proves certain ENOENT absence is distinct from unreliable inode/type/link-count
  metadata; it remains dynamic only inside the design's explicit TOCTOU boundary.
- `::test_assessment_malformed_conflicting_and_unknown_shapes_fail_closed`
  covers absent, unknown, wrong-kind tool names and relative path evidence.
- `::test_assessment_regex_allow_once_id_is_never_dynamic` proves an
  id-shaped/regex-compatible allow id without literal `kind == "allow_once"`
  is insufficient for dynamic approval.
- `::test_assessment_transformed_path_spelling_is_invalid_not_dynamic` proves
  transformed/quoted path spellings are invalid rather than normalized into
  approval evidence.

### 2. Protected-path hard deny — covered

- `tests/test_acp_operator_permission_bridge.py::test_assessment_key_material_extensions_are_hard_denied`
  covers every required key-material extension: `.pem`, `.key`, `.p12`,
  `.pfx`, `.kdbx`, and `.asc`.
- `::test_assessment_protected_paths_are_hard_denied` covers an exact target
  under an explicit configured protected root.
- `::test_symlink_to_explicit_protected_target_hard_denies` and
  `::test_assessment_trailing_space_symlink_uses_exact_protected_target` prove
  post-resolution symlink/canonical-target ordering.
- `::test_assessment_outside_hardlink_to_protected_root_is_not_dynamic` and
  `::test_assessment_unavailable_link_count_hard_denies_dynamic` prove uncertain
  aliasing/metadata does not become dynamic approval.
- The implementation table above maps the complete baseline protected set to
  exact source symbols. The design’s row-2 requirement is extension and
  post-resolution symlink evidence; those are direct tests. The broader table
  remains a conservative backstop, not a complete secrets taxonomy.

### 3. Static allowlist precedence — covered

- `tests/test_acp_operator_permission_bridge.py::test_assessment_static_allowlist_result_is_byte_compatible`
  proves an exact static allow remains synchronous and byte-equal to the legacy
  `permission_decision` result.
- `::test_assessment_static_allowlisted_descendant_result_is_byte_compatible`
  proves the integrated main-branch subtree allowlist semantics also remain
  synchronous and byte-equal: a configured directory grant is static operator
  configuration, not a dynamic approval bypass.
- `::test_static_allowlist_preserves_absent_tool_name_tolerance` proves the
  static path retains its reviewed-config tolerance for absent tool name even
  though dynamic approval requires a recognized read tool name.
- `::test_write_like_shape_is_static_and_synchronous_with_bridge` proves a
  non-read/write-like shape remains synchronous even when the bridge is bound.

### 4. Dynamic disabled observational equivalence — covered

- `tests/test_operator_permission_http_runtime.py::test_disabled_runtime_has_no_operator_permission_infrastructure`
  proves `enabled=false` constructs no coordinator, bridge, channel, or
  coordinator thread.
- `::test_enabled_dynamic_false_constructs_coordinator_but_does_not_bind_bridge`
  proves `dynamic_read_file=false` constructs the runtime-side control-plane
  objects but deliberately leaves the engine transport unbound.
- `tests/test_acp_operator_permission_bridge.py::test_unbound_permission_path_is_byte_equivalent_and_prefilter_inert`
  proves the unbound permission-decision path does not execute the dynamic
  prefilter, creates no bridge task, and returns exactly
  `profile.permission_decision(params)` for static-allow, malformed,
  unknown-tool, non-read, and missing-tool-call shapes.

### 5. Async bridge nonblocking and generation-bound — covered

- `tests/test_acp_operator_permission_bridge.py::test_dynamic_request_is_nonblocking_and_approval_selects_exact_allow_once`
  proves `_handle_request` returns without a response while the operator decision
  is pending, the reader can still process another request, the task is tracked
  rather than fire-and-forget, and provenance/generation are attached to the
  candidate.
- `tests/test_operator_permissions.py::test_submission_is_nonblocking_while_channel_io_is_blocked`
  proves Telegram/channel I/O occurs off the caller/ACP loop rather than inline.
- `tests/test_acp_operator_permission_bridge.py::test_stale_cleanup_cancels_and_detaches_wedged_assessment`
  uses a wedged assessment to prove generation cleanup can cancel and detach the
  bridge task rather than stranding authority or transport state.
- `::test_close_cancels_generation_and_removes_pending_task`,
  `::test_generation_change_before_resolution_prevents_write`, and
  `::test_generation_bound_send_after_invalidation_never_buffers_or_reports_success`
  prove generation binding, strong-task cleanup, and invalidation fencing.
- `src/diploid_agent/acp_client/operator_permission_bridge.py` uses
  `asyncio.to_thread` for assessment; audit, Telegram rendering, and response
  outcome reconciliation are coordinator-worker operations in
  `src/diploid_agent/runtime/operator_permissions.py`.

### 6. Approval selects only literal `allow_once` — covered

- `tests/test_acp_operator_permission_bridge.py::test_dynamic_request_is_nonblocking_and_approval_selects_exact_allow_once`
  asserts the exact selected `allow-exact` wire option.
- `::test_assessment_regex_allow_once_id_is_never_dynamic` rejects the static
  id-shape fallback as dynamic evidence.
- `::test_real_subprocess_exact_read_permission_round_trip_and_deny` captures the
  actual child wire response and asserts exactly the offered
  `opt-allow-read-001` literal `allow_once` option, never `allow_always` or an
  id fallback.

### 7. Deny is once-scoped and never persistent — covered

- `tests/test_acp_operator_permission_bridge.py::test_denial_selects_reject_once_and_reports_once`
  proves `reject_once` selection and exact `denied_via_reject_once` outcome
  reporting.
- `::test_denial_without_reject_once_uses_cancelled_and_reports_cancelled_variant`
  proves cancellation fallback and `denied_via_cancelled` reporting when no
  once-scoped reject exists.
- `::test_expiry_or_cancellation_without_reject_once_uses_cancelled` covers
  non-approval terminal failure shapes.
- `::test_real_subprocess_exact_read_permission_round_trip_and_deny` offers
  `reject_always` as well as `reject_once` and captures selection of only
  `opt-reject-read-001`; it also prompts again after approval, proving no
  positive persistent grant.
- `tests/test_permission_events.py::test_permission_audit_rejects_persistent_permission_decisions`
  proves audit evidence cannot record `allow_always` as a decision.

### 8. Audit-gated prompt/decision acceptance — covered

- `tests/test_operator_permissions.py::test_request_audit_precedes_prompt_send`
  orders durable `request_received` completion before channel send.
- `::test_request_audit_failure_prevents_prompt_send` and
  `::test_prompt_send_started_audit_failure_prevents_prompt_display` prove a
  failed pre-display audit gate prevents any button/prompt.
- `::test_decision_audit_is_durable_before_future_resolution` blocks inside the
  durable decision append and proves the ACP future remains unresolved until the
  append completes.
- `::test_decision_audit_failure_prevents_grant` proves decision audit failure
  returns `unavailable`, resolves fail-closed, and leaves no `decision_accepted`
  row.
- `::test_decision_commit_starting_before_expiry_is_serialization_ordered` proves
  a serialized decision commit that started before expiry does not produce
  contradictory accepted-after-expiry evidence.

### 9. Timeout expiry fails closed exactly once — covered

- `tests/test_operator_permissions.py::test_expired_click_loses_even_when_expiry_worker_has_not_yet_woken`
  advances time before a click, proves expiry wins, no approval is counted, the
  future resolves `expired`, and a replay remains `expired`.
- `::test_first_expiry_allows_one_retry_and_second_expiry_binds_suppression`
  independently exercises repeated exact expiry behavior.
- `tests/test_operator_permission_http_runtime.py::test_http_decision_expired_unknown_and_forbidden_statuses`
  proves the HTTP surface reports expired exactly and the future resolves
  fail-closed.

### 10. Wrong identity/id/replay/scope/message never grants — covered

- `tests/test_operator_permissions.py::test_wrong_chat_user_message_unknown_replay_and_unsupported_decisions_never_grant`
  covers wrong chat, wrong user, wrong message id, unsupported scope, unknown
  request, and replay after acceptance while asserting the pending future never
  resolves for forbidden/unknown shapes.
- `tests/test_operator_permission_http_runtime.py::test_http_decision_expired_unknown_and_forbidden_statuses`
  covers exact HTTP status semantics for wrong chat/user/message binding.
- `tests/test_telegram_poll.py::test_permission_wrong_chat_or_user_never_posts_and_is_not_authorized`
  and `::test_permission_invalid_callback_user_identity_never_posts` prove wrong
  or malformed Telegram operator identity never reaches ingress.

### 11. Permission callback never becomes a model-visible user turn — covered

- `tests/test_telegram_poll.py::test_permission_callback_never_reaches_command_or_turn_worker`
  proves no command handler, queued input, turn worker, or active worker is
  reached.
- `::test_permission_allow_callback_posts_exact_evidence_and_consumes_turn` also
  asserts pending inputs/active workers remain empty and the message id is not
  recorded as ordinary user-message state.
- `::test_permission_namespace_typed_text_is_consumed_and_debug_logged` drives a
  real non-callback text update through `_handle_update`; it cannot post, become
  a command, become a turn, or clear a keyboard, and emits only privacy-safe
  debug observability.

### 12. First terminal state wins — covered

- `tests/test_operator_permissions.py::test_concurrent_duplicate_decisions_have_first_terminal_wins_idempotence`
  races duplicate decisions and observes exactly one `accepted` plus one
  `already_terminal`.
- `::test_conflicting_allow_then_deny_uses_first_terminal_decision` proves a
  later opposite decision cannot reverse the first terminal authority.
- `::test_expired_click_loses_even_when_expiry_worker_has_not_yet_woken` covers
  expiry/click ordering.
- `::test_decision_commit_starting_before_expiry_is_serialization_ordered` covers
  the serialized commit/expiry boundary.

### 13. Restart/shutdown/transport loss never rehydrates authority — covered

- `tests/test_operator_permissions.py::test_transport_generation_cancellation_is_fail_closed_and_generation_bound`
  proves transport generation cancellation is terminal and generation-bound.
- `::test_shutdown_cancels_pending_and_late_submissions_fail_closed` proves
  shutdown cancels pending authority and later submissions fail closed.
- `::test_new_coordinator_does_not_rehydrate_pending_audit_authority` creates a
  fresh coordinator and proves old prompt evidence is unknown rather than live
  approvable authority.
- `tests/test_acp_operator_permission_bridge.py::test_close_cancels_generation_and_removes_pending_task`,
  `::test_client_close_after_forced_loop_stop_cancels_real_operator_authority`,
  and `::test_never_started_client_close_invalidates_operator_generation` cover
  live transport close/restart shapes.
- `tests/test_telegram_poll.py::test_permission_disabled_or_nontelegram_backend_consumes_unknown_without_post`
  and stale/unknown ingress coverage prove dead keyboards/ids cannot mint
  authority. There is deliberately no startup reconciliation in v1; stale crash
  keyboards are an accepted UX limitation bounded by unknown/expired fail-closed
  clicks, not reused authority.

### 14. Non-foreground lanes fail closed — covered

- `tests/test_acp_operator_permission_bridge.py::test_missing_or_nonforeground_provenance_never_submits_candidate`
  proves missing/non-foreground transport provenance never submits a candidate.
- `tests/test_operator_permissions.py::test_malformed_and_ineligible_candidates_fail_closed_without_prompt_or_audit`
  now enumerates every non-foreground lane class (`system_background`,
  `continuation_or_resumed`, `automation`, `memory_background`,
  `task_subagent`, and `unknown`) and proves no prompt or audit row is created.
- `tests/test_provenance.py::test_wake_reason_lane_matrix_is_nonforeground_where_required`
  and `::test_task_memory_and_continuation_lanes_are_nonforeground` prove the
  trusted ingress/scheduler assignment matrix.
- `tests/test_provenance.py::test_plugin_substituted_request_cannot_upgrade_provenance`
  and `::test_real_hook_fanout_sealed_context_cannot_upgrade_provenance` prove
  plugin/hook paths cannot launder provenance into foreground authority.

### 15. Singular operator chat/origin binding — covered

- `tests/test_operator_permissions.py::test_malformed_and_ineligible_candidates_fail_closed_without_prompt_or_audit`
  covers a non-configured origin chat and zero/invalid provenance shapes.
- `tests/test_acp_operator_permission_bridge.py::test_multiple_active_prompts_make_provenance_ineligible`
  proves ambiguous active-prompt provenance is not trusted.
- `tests/test_telegram_poll.py::test_permission_wrong_chat_or_user_never_posts_and_is_not_authorized`
  and `::test_permission_callback_respects_allowed_chats_admission_first` prove
  transport admission is distinct from and precedes operator authorization.
- Coordinator binding in rows 10/24 additionally requires exact configured chat,
  user, and message-id equality before any acceptance.

### 16. Repeat-window arithmetic — covered

- `tests/test_operator_permissions.py::test_denial_binds_repeat_suppression_immediately`
  proves immediate denial suppression across a changed session and audit as
  `suppressed_repeat`.
- `::test_first_expiry_allows_one_retry_and_second_expiry_binds_suppression`
  proves first expiry permits exactly one re-prompt and the second consecutive
  expiry suppresses.
- `::test_transport_cancellation_does_not_reset_expiry_streak` proves transport
  cancellation is not an expiry-resetting approval.
- `::test_approval_resets_expiry_streak_and_creates_no_positive_cache` proves
  approval resets the expiry streak but a later same read still prompts and
  requires a new decision.
- `::test_repeat_suppression_is_memory_only_in_a_new_coordinator` proves restart
  loses in-memory suppression rather than durably rehydrating it.

### 17. Telegram rendering honesty and exact shape — covered

- `tests/test_telegram_approval_adapter.py::test_initial_prompt_exact_copy_keyboard_and_plain_text_shape`
  proves exact initial copy, no parse mode/entities/link preview, and exactly two
  buttons on separate rows with bounded callback data.
- `::test_initial_prompt_omits_requested_path_when_it_matches_resolved` and
  `::test_terminal_requested_path_is_preserved_only_when_different` prove honest
  resolved/requested labeling.
- `::test_initial_prompt_escapes_newline_control_and_nonascii_paths_losslessly`
  proves JSON/ASCII escaping of newline, control, and non-ASCII lookalike path
  text without silent truncation.
- `::test_overlong_initial_render_fails_before_any_api_call`,
  `::test_nonascii_persona_counts_honestly_toward_utf16_fit`, and
  `::test_terminal_render_over_budget_fails_before_edit` prove over-budget paths
  or evidence fail closed before network I/O.
- `::test_terminal_approved_written_exact_copy_and_keyboard_clearing_edit`,
  `::test_terminal_approved_but_not_delivered_exact_copy`,
  `::test_terminal_denied_exact_copy_for_positive_response_variants`,
  `::test_terminal_denied_without_written_response_makes_no_child_claim`,
  `::test_terminal_expired_exact_copy`,
  `::test_terminal_transport_and_shutdown_cancellation_exact_copy`, and
  `::test_terminal_failed_closed_categories_exact_copy` prove exact terminal
  copy and independent authority/wire honesty.
- `::test_terminal_first_failure_then_success_is_exactly_two_idempotent_edits`,
  `::test_terminal_repeated_failure_uses_at_most_two_edits_and_returns_render_failed`,
  and `::test_terminal_message_not_modified_is_successful_idempotent_edit` prove
  edit-in-place terminal rendering with at most one bounded retry.
- `::test_callback_acknowledgement_helper_exact_strings` proves terse callback
  text; no path is included.
- `tests/test_acp_operator_permission_bridge.py::test_real_subprocess_exact_read_permission_round_trip_and_deny`
  asserts child-controlled freeform/raw payload text is absent from prompt and
  audit output.

### 18. Adapter is send-only; poller cannot convert callbacks — covered

- `tests/test_telegram_approval_adapter.py::test_adapter_public_surface_is_send_only`
  proves the public adapter surface is exactly `send_prompt`, `apply_terminal`,
  `close`, and `from_config`.
- `src/diploid_agent/transport/telegram/approval_adapter.py` is narrow seam
  evidence: runtime network calls are `sendMessage` and terminal
  `editMessageText`; there is no `getUpdates`, webhook creation/mutation, or
  update ingestion path in the adapter.
- `tests/test_telegram_approval_adapter.py::test_constructor_is_shape_only_and_makes_no_network_call`
  and `tests/test_operator_permission_http_runtime.py::test_enabled_default_constructs_telegram_adapter_without_startup_network`
  prove construction does not probe Telegram.
- `tests/test_telegram_poll.py::test_permission_interception_precedes_pending_ask_handling`,
  `::test_permission_callback_never_reaches_command_or_turn_worker`, and
  `::test_valid_ask_callback_still_dispatches_model_visible_answer` prove
  permission callbacks bypass ask/user-turn semantics while ordinary asks still
  behave as model-visible asks.

### 19. Authority, wire, and render state are independent — covered

- `tests/test_operator_permissions.py::test_write_failure_outcome_is_audited_and_wire_aware_render_still_applies`
  proves an accepted authority plus `write_failed` wire outcome still renders
  wire-aware terminal evidence.
- `::test_already_cancelled_future_is_reconciled_when_owning_loop_never_runs` and
  `::test_pending_future_loop_accepts_but_never_runs_is_finalized` prove child
  abandonment/stalled-loop outcomes are reconciled as write failure rather than
  stale affirmative evidence.
- `tests/test_telegram_approval_adapter.py::test_terminal_approved_but_not_delivered_exact_copy`
  proves approved-but-not-delivered rendering, while
  `::test_terminal_denied_without_written_response_makes_no_child_claim` proves
  non-approved/no-write states make no false child-response claim.
- `tests/test_acp_operator_permission_bridge.py::test_denied_write_failure_never_claims_a_child_response_variant`
  and `::test_write_failure_reports_correlated_outcome_exactly_once` prove exact
  wire-failure evidence.
- The realistic integration test asserts independent `authority_state`,
  `acp_wire_outcome`, terminal render text, and audit rows for both approval and
  denial.

### 20. `_on_request` cannot bypass authoritative assessment — covered

- `tests/test_acp_operator_permission_bridge.py::test_legacy_on_request_cannot_bypass_assessment_when_bridge_bound`
  binds both a legacy hook and the operator bridge, uses a write-like shape, and
  proves the hook is not called and cannot return an approval bypass.

### 21. Audit rows are append-only, schemaed, once-scoped, stateful, and redacted — covered

- `tests/test_permission_events.py::test_append_durable_writes_schema_state_provenance_and_evidence`
  proves schema, scope, provenance, lane, separate authority/wire/render states,
  JSONL append behavior, and restrictive file mode.
- `::test_append_durable_orders_write_flush_file_fsync_close_and_directory_fsync`,
  `::test_append_durable_failure_propagates`, and
  `::test_directory_fsync_failure_propagates` prove the durability ordering and
  failure propagation required for gate rows.
- `::test_permission_audit_rejects_raw_payload_secret_and_freeform_evidence_keys`,
  `::test_permission_audit_rejects_nested_evidence`,
  `::test_permission_audit_requires_once_scope`, and
  `::test_permission_audit_rejects_persistent_permission_decisions` prove
  redaction/schema fail-closed behavior.
- `tests/test_operator_permissions.py::test_audit_rows_use_schema_scope_state_tuples_and_no_raw_payloads`
  proves runtime rows carry the exact tuple and no raw payloads.
- `tests/test_acp_operator_permission_bridge.py::test_real_subprocess_exact_read_permission_round_trip_and_deny`
  asserts exact event ordering for both round trips, once scope, lane provenance,
  decision evidence, deny variant evidence, and absence of child-controlled raw
  payload/freeform evidence.

### 22. Existing ask-block regressions remain green — covered

- `tests/test_telegram_poll.py::test_send_text_extracts_ask_block_and_sends_keyboard`,
  `::test_answer_ask_callback`, `::test_cancel_ask_callback`, and
  `::test_valid_ask_callback_still_dispatches_model_visible_answer` are direct
  ask-block regression controls around the new permission interception.
- The full-suite gate in row 26 is the aggregate regression evidence that the
  pre-existing ask tests remain green.

### 23. Enabled startup fails closed on missing operator/auth/audit safety — covered

- `tests/test_config.py::test_operator_permissions_enabled_rejects_zero_operator_ids`
  covers zero operator chat/user ids.
- `::test_operator_permissions_enabled_rejects_missing_or_empty_api_key` covers
  absent and empty harness API keys.
- `::test_operator_permissions_enabled_rejects_audit_path_inside_agent_writable_root`,
  `::test_operator_permissions_enabled_rejects_audit_path_inside_write_file_allowlist`,
  `::test_operator_permissions_enabled_rejects_case_variant_audit_path_inside_writable_root`,
  `::test_operator_permissions_enabled_rejects_firmlink_alias_audit_path`,
  `::test_operator_permissions_enabled_rejects_audit_path_inside_mcp_child_runtime`,
  `::test_operator_permissions_enabled_rejects_hard_linked_audit_file`, and
  `::test_operator_permissions_enabled_rejects_unusable_audit_parent` cover
  unsafe audit location, write-allowlist writability, aliasing, hard-link, and
  parent-usability shapes.
- `tests/test_operator_permission_http_runtime.py::test_enabled_default_without_telegram_token_fails_closed`
  proves runtime construction with enabled permissions but no Telegram token
  fails before leaving a coordinator thread.
- `tests/test_config.py::test_operator_permissions_validation_error_does_not_echo_secrets`
  proves validation failure does not leak configured secret material.

### 24. Exact request/chat/user/message equality and strict bodies — covered

- `tests/test_operator_permissions.py::test_wrong_chat_user_message_unknown_replay_and_unsupported_decisions_never_grant`
  is the direct coordinator equality/replay test.
- `tests/test_operator_permission_http_runtime.py::test_http_decision_expired_unknown_and_forbidden_statuses`
  proves exact HTTP forbidden semantics for mismatched chat/user/message id.
- `::test_permission_route_strict_bodies_never_grant_or_echo_extra_payload`
  covers extra fields, wrong schema/action/scope, malformed/coerced ids, control
  text, missing request id, duplicate JSON keys, and no echo of payload markers.
- `::test_permission_route_json_recursion_error_is_malformed_without_echo`
  proves parser recursion failure is a sanitized malformed response without
  content echo.
- `::test_permission_route_oversized_body_is_rejected_before_json_acceptance`
  uses valid decision JSON plus trailing whitespace that would otherwise parse
  and accept; the 422 plus still-pending future proves pre-parse size rejection.
  `::test_permission_route_chunked_oversized_body_is_rejected_before_json_acceptance`
  proves the streamed/no-content-length path is bounded by the same budget.
- `tests/test_telegram_poll.py::test_permission_post_and_response_failures_are_not_recorded_or_cleared`
  covers ingress response contradiction/mismatch shapes, including wrong
  authority/decision consistency, before keyboard clearing.

### 25. Poller interception, identity, bounded ingress, and no user-turn conversion — covered

- `tests/test_telegram_poll.py::test_permission_interception_precedes_pending_ask_handling`
  proves interception occurs before ordinary pending-ask handling and preserves
  the pending ask.
- `::test_parse_update_callback_query_preserves_exact_user_id` and
  `::test_parse_update_callback_query_rejects_invalid_user_id_shape` prove exact
  callback user identity preservation/rejection.
- `::test_permission_allow_callback_posts_exact_evidence_and_consumes_turn`
  proves exact decision-body evidence, harness key use, and bounded timeout
  (`0.25` in the fixture) at ingress.
- `tests/test_telegram_poll.py::test_permission_decision_timeout_is_finite_positive`
  proves zero, negative, boolean, NaN, and infinite ingress timeouts are rejected.
- `::test_permission_callback_never_reaches_command_or_turn_worker` and
  `::test_permission_namespace_typed_text_is_consumed_and_debug_logged` prove no
  ask/user-turn conversion for callback or typed reserved-namespace input.

### 26. Privacy, lint, format, and full test gates — covered by final gate execution

The required final commands are:

```sh
.venv/bin/python -m pytest tests/test_operator_permissions.py tests/test_acp_operator_permission_bridge.py tests/test_operator_permission_http_runtime.py tests/test_telegram_approval_adapter.py tests/test_telegram_poll.py -q -n 0
.venv/bin/python -m pytest tests -q
python3 probes/privacy_scan.py --worktree
python3 probes/privacy_scan.py --content-file docs/operator-permission-validation.md
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
git diff --check
```

Observed final controller results on the merged `main` integration tree,
after composing the branch with main's `0.6.25` subtree-allowlist and
subagent-model fail-loud changes:

- focused five-file batch: **396 passed, 1 warning**;
- full test suite: **2321 passed, 10 skipped, 22 warnings**;
- `python3 probes/privacy_scan.py --worktree`: `privacy scan: clean`;
- `python3 probes/privacy_scan.py --content-file docs/operator-permission-validation.md`: `privacy scan: clean`;
- `.venv/bin/ruff check src tests`: `All checks passed!`;
- `.venv/bin/ruff format --check src tests`: `273 files already formatted`;
- `git diff --check`: clean.

The extra focused test relative to the pre-merge branch is
`::test_assessment_static_allowlisted_descendant_result_is_byte_compatible`.
It was added during merge integration because main had intentionally changed
allowlisted directory entries to subtree semantics while the branch's
assessment layer still recognized only exact entries; the merged tree now
preserves the configured static outcome for both exact and descendant paths.

One pre-existing, unmodified Telegram client-pool test
(`tests/test_telegram_poll.py::test_turn_worker_run_turn_closes_pool_thread_client`)
flaked once in a preliminary post-repair focused run, then passed in isolation;
the exact required focused batch and the full suite were subsequently green as
recorded above. No row in this matrix is left as an unexamined checklist item;
the only accepted implementation residual is the bounded threadpool availability
residual adjudicated above, and the deliberate v1 non-goal/limitation that
hard-crash stale keyboards are not reconciled at startup but fail closed as
unknown/expired.

### Post-merge corrective evidence — Theia static audit

The peer static audit of `permission-plane-integration` produced three
high-confidence mechanical repairs: privacy-minimized MCP evidence now counts
`peer_endpoints`, enabled operator-permission validation treats configured
`write_file_allowlist` roots as agent-writable audit exclusions, and write
allowlist entries that are themselves symlinks fail closed. The explicit
`peer_endpoints` checks in backend-`none` and t1 validation are now covered as
defense in depth. Corrective documentation also states the residual macOS
boundary plainly: literal-IPv4 peer endpoints enforce only the declared port in
seatbelt, and endpoint networking retains the documented local mDNSResponder
unix-socket compatibility grant.

Observed corrective controller results:

- focused seven-file batch
  (`test_acp_substrate.py`, `test_config.py`,
  `test_acp_operator_permission_bridge.py`, `test_operator_permissions.py`,
  `test_acp_mcp_bridge.py`, `test_agy_child_containment.py`, `test_context.py`):
  **504 passed**;
- full test suite: **2348 passed, 10 skipped, 22 warnings**;
- `python3 probes/privacy_scan.py --worktree`: `privacy scan: clean`;
- `python3 probes/privacy_scan.py --content-file docs/operator-permission-validation.md`: `privacy scan: clean`;
- `.venv/bin/ruff check src tests`: `All checks passed!`;
- `.venv/bin/ruff format --check src tests`: `273 files already formatted`;
- `git diff --check`: clean.

Corrective review follow-up: independent review found that the merged renderer
had dropped the validated `https-outbound` egress branch. The follow-up repair
restores the TCP 443 rendering path, adds
`tests/test_agy_child_containment.py::test_https_outbound_emits_remote_tcp_443`,
and tightens nearby hostname error wording so it does not imply remote-host
pinning.

Observed follow-up controller results:

- focused seven-file batch: **505 passed**;
- full test suite: **2349 passed, 10 skipped, 22 warnings**;
- privacy scan, Ruff lint/format, and `git diff --check`: green.

Second corrective review follow-up: the restored `https-outbound` branch now
also rejects harness URL/key material before rendering unrestricted TCP 443
egress, preserving the harness-environment/loopback-scope separation.
`tests/test_agy_child_containment.py::test_https_outbound_rejects_harness_env`
covers both harness environment keys.

Observed second follow-up controller results:

- focused seven-file batch: **507 passed**;
- full test suite: **2351 passed, 10 skipped, 22 warnings**;
- privacy scan, Ruff lint/format, and `git diff --check`: green.
