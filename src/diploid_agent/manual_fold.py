"""Deterministic seam artifacts for harness-managed manual folds.

The manual-fold path deliberately does not invoke substrate ``/compact``.  It
writes a closed-schema manifest and a model-readable restoration bundle from a
small set of sanctioned local files, then the session layer archives the active
session.  The first post-fold user prompt consumes ``pending.json`` at most
once and carries the restoration bundle into the fresh session.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from diploid_agent._compat import atomic_replace, fsync_dir
from diploid_agent.config import ManualFoldConfig
from diploid_agent.models import SessionRecord

SEAM_SCHEMA = "manual-fold-seam/v1"
PENDING_SCHEMA_V1 = "manual-fold-pending/v1"
PENDING_SCHEMA = "manual-fold-pending/v2"
RESTORATION_SENTINEL = "<!-- manual-fold-restoration:v1 -->"
MANIFEST_NAME = "manifest.json"
RESTORATION_NAME = "restoration.md"
PENDING_NAME = "pending.json"
DELIVERY_NAME = "delivery.json"
DELIVERY_SCHEMA = "manual-fold-delivery/v1"
FOLDS_DIR = "manual-folds"

_COMPRESSIBLE_ORDER = (
    "promoted_memory",
    "self_state",
    "chat_memory",
    "persona_memory",
)
_SOURCE_ORDER = (
    "self_state",
    "chat_memory",
    "promoted_memory",
    "open_items",
    "persona_memory",
)

_MANIFEST_KEYS = {
    "schema",
    "fold_id",
    "chat_id",
    "created_at",
    "session",
    "budget",
    "degradation",
    "next_safe_action",
    "posture",
    "sources",
    "open_items",
    "restoration",
}
_SESSION_KEYS = {
    "session_number",
    "session_id",
    "turn_number",
    "model",
    "parent",
    "label",
    "cwd",
    "created_at",
    "updated_at",
}
_BUDGET_KEYS = {
    "applicable_window_tokens",
    "window_known",
    "window_source",
    "nominal_window_tokens",
    "target_ratio",
    "hard_max_ratio",
    "output_reserve_tokens",
    "headroom_factor",
    "chars_per_token",
    "target_tokens",
    "hard_max_tokens",
    "estimated_tokens",
    "fit",
}
# ``window_source`` was added after manual-fold-seam/v1 artifacts first
# shipped. It remains part of the closed shape when present, but legacy v1
# manifests without it must continue to validate so pending restorations do
# not wedge across an upgrade.
_BUDGET_REQUIRED_KEYS = _BUDGET_KEYS - {"window_source"}
_DEGRADATION_KEYS = {"state", "overflow", "notes"}
_SOURCE_KEYS = {
    "id",
    "path",
    "sha256",
    "bytes",
    "criticality",
    "inclusion",
    "truncated",
    "degraded",
}
_OPEN_ITEMS_KEYS = {"state", "path", "sha256", "bytes", "line_count", "lines"}
_OPEN_ITEM_LINE_KEYS = {"index", "sha256", "bytes"}
_RESTORATION_KEYS = {"path", "sha256", "bytes", "estimated_tokens"}
_PENDING_V1_KEYS = {
    "schema",
    "chat_id",
    "fold_id",
    "created_at",
    "manifest_path",
    "manifest_sha256",
    "restoration_path",
    "restoration_sha256",
}
_PENDING_KEYS = _PENDING_V1_KEYS | {
    "lifecycle_state",
    "state_updated_at",
    "failure",
    "rearm_count",
}
_PENDING_STATES = {"pending", "uncertain"}


class ManualFoldError(ValueError):
    """A manual-fold artifact or pending marker is missing, unsafe, or invalid."""


@dataclass(frozen=True)
class ManualFoldArtifact:
    """Written manual-fold artifact pair."""

    fold_id: str
    artifact_dir: Path
    manifest_path: Path
    restoration_path: Path
    manifest_sha256: str
    restoration_sha256: str
    restoration_text: str
    manifest: dict[str, Any]


@dataclass(frozen=True)
class PendingRestoration:
    """Validated pending restoration marker plus its bundle text."""

    fold_id: str
    created_at: str
    manifest_path: Path
    restoration_path: Path
    manifest_sha256: str
    restoration_sha256: str
    restoration_text: str
    source_session_number: int
    source_session_id: str
    lifecycle_state: str = "pending"
    failure: str = ""
    rearm_count: int = 0


@dataclass(frozen=True)
class _Source:
    key: str
    path: Path
    criticality: str
    data: bytes | None

    @property
    def present(self) -> bool:
        return self.data is not None

    @property
    def byte_count(self) -> int:
        return len(self.data or b"")

    @property
    def sha256(self) -> str | None:
        if self.data is None:
            return None
        return hashlib.sha256(self.data).hexdigest()


def _canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iso_time(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=UTC).isoformat(timespec="seconds")


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ManualFoldError(f"{label} must not be a symlink")


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        atomic_replace(Path(tmp_name), path)
        fsync_dir(path.parent)
    finally:
        Path(tmp_name).unlink(missing_ok=True)


def _load_source(path: Path, key: str, criticality: str) -> _Source:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return _Source(key=key, path=path, criticality=criticality, data=None)
    except OSError as exc:
        raise ManualFoldError(f"cannot stat sanctioned source {key} at {path}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ManualFoldError(f"sanctioned source {key} at {path} must not be a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise ManualFoldError(f"sanctioned source {key} at {path} must be a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return _Source(key=key, path=path, criticality=criticality, data=None)
    except OSError as exc:
        raise ManualFoldError(f"cannot read sanctioned source {key} at {path}: {exc}") from exc
    with os.fdopen(fd, "rb") as handle:
        fst = os.fstat(handle.fileno())
        if not stat.S_ISREG(fst.st_mode):
            raise ManualFoldError(f"sanctioned source {key} at {path} must be a regular file")
        data = handle.read()
    return _Source(key=key, path=path, criticality=criticality, data=data)


def _decode_utf8(source: _Source) -> str | None:
    if source.data is None:
        return None
    try:
        return source.data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _exact_path(path: Path) -> str:
    return str(path.expanduser().absolute())


def _estimate_tokens(text: str, chars_per_token: float) -> int:
    return max(1, math.ceil(len(text.encode("utf-8")) / max(chars_per_token, 0.1)))


def _source_pin_lines(sources: dict[str, _Source], inclusion: dict[str, str]) -> list[str]:
    lines = []
    for key in _SOURCE_ORDER:
        source = sources[key]
        digest = source.sha256 or "(absent)"
        lines.append(
            f"- {key}: path={_exact_path(source.path)} sha256={digest} "
            f"bytes={source.byte_count} inclusion={inclusion[key]}"
        )
    return lines


def _open_lines(source: _Source) -> list[str] | None:
    text = _decode_utf8(source)
    if text is None:
        return None
    return [line for line in text.splitlines() if line.strip()]


def _compose_restoration(
    *,
    fold_id: str,
    chat_id: str,
    created_at: str,
    record: SessionRecord,
    sources: dict[str, _Source],
    inclusion: dict[str, str],
    open_lines: list[str] | None,
    degradation_state: str,
    overflow: bool,
    next_safe_action: str,
    posture: str,
) -> str:
    parts: list[str] = [
        RESTORATION_SENTINEL,
        "## Manual fold restoration bundle",
        "\n".join(
            [
                f"- schema: {SEAM_SCHEMA}",
                f"- fold_id: {fold_id}",
                f"- chat_id: {chat_id}",
                f"- created_at: {created_at}",
                f"- source_session_number: {record.session_number}",
                f"- source_session_id: {record.session_id}",
                f"- source_turn_number: {record.turn_number}",
                f"- source_model: {record.model}",
                f"- parent_session_number: {record.parent if record.parent is not None else 'none'}",
                f"- next_safe_action: {next_safe_action}",
                f"- degradation_state: {degradation_state}",
                f"- overflow: {'true' if overflow else 'false'}",
                "- substrate_compact_invoked: false",
            ]
        ),
        "### Exact source pins\n\n" + "\n".join(_source_pin_lines(sources, inclusion)),
    ]

    if inclusion["open_items"] == "inline-full" and open_lines is not None:
        ledger = "\n".join(open_lines) if open_lines else "(empty ledger)"
        parts.append(
            "### Open items ledger (exact-critical; atomic lines)\n\n~~~~text\n" + ledger + "\n~~~~"
        )
    elif inclusion["open_items"] == "pointer":
        parts.append(
            "### Open items ledger (exact-critical pointer)\n\n"
            "The ledger is not inlined in this bundle. Use the exact pinned path and digest "
            "above before relying on open-item state."
        )
    else:
        parts.append("### Open items ledger\n\nNo open-items ledger was present at the fold.")

    context_parts: list[str] = []
    for key in _COMPRESSIBLE_ORDER:
        source = sources[key]
        state = inclusion[key]
        title = f"#### {key} — {state}"
        pin = f"path={_exact_path(source.path)} sha256={source.sha256 or '(absent)'}"
        if state == "inline-full":
            text = _decode_utf8(source) or ""
            context_parts.append(f"{title}\n\n{pin}\n\n~~~~text\n{text}\n~~~~")
        elif state == "pointer":
            context_parts.append(
                f"{title}\n\n{pin}\n\n"
                "Body omitted from the prompt bundle; use the exact pinned local file if needed."
            )
        else:
            context_parts.append(f"{title}\n\n{pin}\n\nSource was absent at the fold.")
    parts.append("### Compressible restoration context\n\n" + "\n\n".join(context_parts))

    parts.append(
        "### Operator posture\n\n"
        f"{posture} This fold was harness-managed and operator-invoked. The prior ACP session "
        "was archived locally; substrate `/compact` was not invoked. Treat this bundle as a "
        "deterministic seam, not as a semantic summary: exact-critical fields are mechanical, "
        "and pointered bodies must be read from their pinned local paths when needed."
    )
    return "\n\n".join(parts) + "\n"


def _degradation(
    inclusion: dict[str, str],
    *,
    overflow: bool,
    window_known: bool,
    exact_pointer_reason: str | None,
) -> tuple[str, str, list[str]]:
    notes: list[str] = []
    exact_pointer = inclusion["open_items"] == "pointer"
    compressible_pointered = any(
        inclusion[key] == "pointer" for key in _COMPRESSIBLE_ORDER if key in inclusion
    )
    if exact_pointer:
        notes.append(exact_pointer_reason or "exact-critical open-items ledger is pointered")
    if compressible_pointered:
        notes.append("one or more compressible source bodies are represented by exact pointers")
    if overflow:
        notes.append("bundle exceeded the target budget but remained within the hard maximum")
    if not window_known:
        notes.append("model context window was unknown; compressible bodies were pointered")

    if exact_pointer:
        state = "exact-critical-pointered"
        action = "ask-operator"
    elif not window_known or compressible_pointered or overflow:
        state = "pointered" if compressible_pointered else "over-target"
        action = "recall-first"
    else:
        state = "none"
        action = "continue"
    return state, action, notes


def _source_entries(sources: dict[str, _Source], inclusion: dict[str, str]) -> list[dict[str, Any]]:
    entries = []
    for key in _SOURCE_ORDER:
        source = sources[key]
        entries.append(
            {
                "id": key,
                "path": _exact_path(source.path),
                "sha256": source.sha256,
                "bytes": source.byte_count,
                "criticality": source.criticality,
                "inclusion": inclusion[key],
                "truncated": False,
                "degraded": inclusion[key] == "pointer",
            }
        )
    return entries


def _open_items_manifest(
    source: _Source, inclusion: str, lines: list[str] | None
) -> dict[str, Any]:
    line_entries = []
    for index, line in enumerate(lines or [], start=1):
        raw = line.encode("utf-8")
        line_entries.append(
            {
                "index": index,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "bytes": len(raw),
            }
        )
    return {
        "state": inclusion,
        "path": _exact_path(source.path),
        "sha256": source.sha256,
        "bytes": source.byte_count,
        "line_count": len(lines or []),
        "lines": line_entries,
    }


def _validate_exact_keys(
    obj: dict[str, Any],
    allowed: set[str],
    label: str,
    *,
    required: set[str] | None = None,
) -> None:
    keys = set(obj)
    unknown = sorted(keys - allowed)
    missing = sorted((allowed if required is None else required) - keys)
    if unknown or missing:
        bits = []
        if unknown:
            bits.append("unknown fields " + ",".join(unknown))
        if missing:
            bits.append("missing fields " + ",".join(missing))
        raise ManualFoldError(f"invalid {label}: {'; '.join(bits)}")


def validate_manifest(manifest: dict[str, Any]) -> None:
    """Validate the closed ``manual-fold-seam/v1`` manifest shape."""
    if not isinstance(manifest, dict):
        raise ManualFoldError("manifest is not an object")
    _validate_exact_keys(manifest, _MANIFEST_KEYS, "manifest")
    if manifest["schema"] != SEAM_SCHEMA:
        raise ManualFoldError(f"unsupported manifest schema {manifest['schema']!r}")
    _validate_exact_keys(manifest["session"], _SESSION_KEYS, "manifest.session")
    _validate_exact_keys(
        manifest["budget"],
        _BUDGET_KEYS,
        "manifest.budget",
        required=_BUDGET_REQUIRED_KEYS,
    )
    _validate_exact_keys(manifest["degradation"], _DEGRADATION_KEYS, "manifest.degradation")
    _validate_exact_keys(manifest["open_items"], _OPEN_ITEMS_KEYS, "manifest.open_items")
    _validate_exact_keys(manifest["restoration"], _RESTORATION_KEYS, "manifest.restoration")
    if not isinstance(manifest["sources"], list):
        raise ManualFoldError("manifest.sources is not a list")
    for source in manifest["sources"]:
        if not isinstance(source, dict):
            raise ManualFoldError("manifest source entry is not an object")
        _validate_exact_keys(source, _SOURCE_KEYS, "manifest source")
    for line in manifest["open_items"]["lines"]:
        _validate_exact_keys(line, _OPEN_ITEM_LINE_KEYS, "manifest open-item line")
    if manifest["next_safe_action"] not in {"continue", "recall-first", "ask-operator", "stop"}:
        raise ManualFoldError("manifest next_safe_action is invalid")


def validate_pending(data: dict[str, Any]) -> None:
    """Validate a v1 or v2 manual-fold pending marker shape."""
    if not isinstance(data, dict):
        raise ManualFoldError("pending marker is not an object")
    schema = data.get("schema")
    if schema == PENDING_SCHEMA_V1:
        _validate_exact_keys(data, _PENDING_V1_KEYS, "pending marker")
        return
    if schema != PENDING_SCHEMA:
        raise ManualFoldError(f"unsupported pending schema {schema!r}")
    _validate_exact_keys(data, _PENDING_KEYS, "pending marker")
    if data["lifecycle_state"] not in _PENDING_STATES:
        raise ManualFoldError("pending marker lifecycle state is unsupported")
    if not isinstance(data["state_updated_at"], str) or not data["state_updated_at"]:
        raise ManualFoldError("pending marker state timestamp is not a non-empty string")
    if not isinstance(data["failure"], str):
        raise ManualFoldError("pending marker failure is not a string")
    if (
        isinstance(data["rearm_count"], bool)
        or not isinstance(data["rearm_count"], int)
        or data["rearm_count"] < 0
    ):
        raise ManualFoldError("pending marker rearm count is not a non-negative integer")


def manual_fold_root(chat_dir: Path) -> Path:
    return chat_dir / FOLDS_DIR


def pending_path(chat_dir: Path) -> Path:
    return manual_fold_root(chat_dir) / PENDING_NAME


def write_manual_fold(
    *,
    chat_id: str,
    chat_dir: Path,
    record: SessionRecord,
    self_state_path: Path,
    chat_memory_path: Path,
    promoted_memory_path: Path,
    open_items_path: Path,
    persona_memory_path: Path,
    config: ManualFoldConfig,
    context_window: int | None,
    chars_per_token: float,
    window_source: str | None = None,
    now: float | None = None,
) -> ManualFoldArtifact:
    """Build and write a deterministic fold artifact pair before session mutation."""
    now = time.time() if now is None else now
    created_at = _iso_time(now)
    conservative_cpt = min(max(chars_per_token, 1.0), 4.0)
    window_known = context_window is not None
    effective_window_source = "nominal_default" if not window_known else (window_source or "model")
    applicable_window = context_window or config.nominal_window_tokens
    available_window = max(1, applicable_window - config.output_reserve_tokens)
    target_tokens = max(1, int(available_window * config.target_ratio * config.headroom_factor))
    hard_tokens = max(
        target_tokens,
        int(available_window * config.hard_max_ratio * config.headroom_factor),
    )

    sources = {
        "self_state": _load_source(self_state_path, "self_state", "compressible"),
        "chat_memory": _load_source(chat_memory_path, "chat_memory", "compressible"),
        "promoted_memory": _load_source(promoted_memory_path, "promoted_memory", "compressible"),
        "open_items": _load_source(open_items_path, "open_items", "exact_critical"),
        "persona_memory": _load_source(persona_memory_path, "persona_memory", "compressible"),
    }
    fingerprint_source = {
        "chat_id": chat_id,
        "session": {
            "session_number": record.session_number,
            "session_id": record.session_id,
            "turn_number": record.turn_number,
            "model": record.model,
            "parent": record.parent,
        },
        "sources": {
            key: {"sha256": source.sha256, "bytes": source.byte_count, "present": source.present}
            for key, source in sorted(sources.items())
        },
    }
    fingerprint = hashlib.sha256(_canonical_json(fingerprint_source).encode("utf-8")).hexdigest()[
        :10
    ]
    stamp = datetime.fromtimestamp(now, tz=UTC).strftime("%Y%m%dT%H%M%SZ")
    fold_id = f"s{record.session_number}-t{record.turn_number}-{stamp}-{fingerprint}"

    open_source = sources["open_items"]
    decoded_open_lines = _open_lines(open_source) if open_source.present else None
    inclusion = {key: "omitted-missing" for key in sources}
    for key, source in sources.items():
        if source.present:
            inclusion[key] = "pointer"
    exact_pointer_reason: str | None = None
    if open_source.present and decoded_open_lines is not None:
        inclusion["open_items"] = "inline-full"
    elif open_source.present:
        exact_pointer_reason = "open-items ledger is not valid UTF-8 and cannot be inlined exactly"

    def compose(current_inclusion: dict[str, str], state: str, action: str, overflow: bool) -> str:
        return _compose_restoration(
            fold_id=fold_id,
            chat_id=chat_id,
            created_at=created_at,
            record=record,
            sources=sources,
            inclusion=current_inclusion,
            open_lines=decoded_open_lines,
            degradation_state=state,
            overflow=overflow,
            next_safe_action=action,
            posture="",
        )

    # Exact-critical material is reserved first: compressible bodies begin as
    # pointers, then earn inline space only when the critical baseline fits.
    state, action, notes = _degradation(
        inclusion,
        overflow=False,
        window_known=window_known,
        exact_pointer_reason=exact_pointer_reason,
    )
    restoration = compose(inclusion, state, action, False)
    estimated = _estimate_tokens(restoration, conservative_cpt)
    if estimated > hard_tokens and inclusion["open_items"] == "inline-full":
        inclusion["open_items"] = "pointer"
        exact_pointer_reason = (
            "open-items ledger exceeded the hard maximum as exact-critical inline material"
        )
        state, action, notes = _degradation(
            inclusion,
            overflow=True,
            window_known=window_known,
            exact_pointer_reason=exact_pointer_reason,
        )
        restoration = compose(inclusion, state, action, True)
        estimated = _estimate_tokens(restoration, conservative_cpt)
    if estimated > hard_tokens:
        raise ManualFoldError(
            "exact-critical manual-fold material cannot fit within the hard maximum even as a minimum manifest"
        )

    overflow = estimated > target_tokens
    if window_known and not overflow:
        for key in _COMPRESSIBLE_ORDER:
            source = sources[key]
            if not source.present or _decode_utf8(source) is None:
                continue
            candidate = dict(inclusion)
            candidate[key] = "inline-full"
            candidate_state, candidate_action, _ = _degradation(
                candidate,
                overflow=False,
                window_known=window_known,
                exact_pointer_reason=exact_pointer_reason,
            )
            candidate_text = compose(candidate, candidate_state, candidate_action, False)
            if _estimate_tokens(candidate_text, conservative_cpt) <= target_tokens:
                inclusion = candidate
                restoration = candidate_text

    estimated = _estimate_tokens(restoration, conservative_cpt)
    overflow = estimated > target_tokens
    if estimated > hard_tokens:
        raise ManualFoldError("manual-fold restoration bundle exceeds the hard maximum")
    state, action, notes = _degradation(
        inclusion,
        overflow=overflow,
        window_known=window_known,
        exact_pointer_reason=exact_pointer_reason,
    )
    fit = "target" if not overflow else "hard_max"
    if not window_known:
        fit = "degraded_unknown_window"
    # Recompose once with final degradation/posture language. Length changes are
    # tiny and bounded; re-check the hard cap afterward rather than assuming fit.
    restoration = _compose_restoration(
        fold_id=fold_id,
        chat_id=chat_id,
        created_at=created_at,
        record=record,
        sources=sources,
        inclusion=inclusion,
        open_lines=decoded_open_lines,
        degradation_state=state,
        overflow=overflow,
        next_safe_action=action,
        posture=(
            "Next safe action is `continue`."
            if action == "continue"
            else f"Next safe action is `{action}` because the seam is degraded."
        ),
    )
    estimated = _estimate_tokens(restoration, conservative_cpt)
    if estimated > hard_tokens:
        raise ManualFoldError(
            "manual-fold restoration bundle exceeds the hard maximum after finalization"
        )

    restoration_sha = _sha256_text(restoration)
    root = manual_fold_root(chat_dir)
    artifact_dir = root / fold_id
    restoration_path = artifact_dir / RESTORATION_NAME
    manifest_path = artifact_dir / MANIFEST_NAME
    manifest: dict[str, Any] = {
        "schema": SEAM_SCHEMA,
        "fold_id": fold_id,
        "chat_id": chat_id,
        "created_at": created_at,
        "session": {
            "session_number": record.session_number,
            "session_id": record.session_id,
            "turn_number": record.turn_number,
            "model": record.model,
            "parent": record.parent,
            "label": record.label,
            "cwd": record.cwd,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        },
        "budget": {
            "applicable_window_tokens": applicable_window,
            "window_known": window_known,
            "window_source": effective_window_source,
            "nominal_window_tokens": config.nominal_window_tokens,
            "target_ratio": config.target_ratio,
            "hard_max_ratio": config.hard_max_ratio,
            "output_reserve_tokens": config.output_reserve_tokens,
            "headroom_factor": config.headroom_factor,
            "chars_per_token": conservative_cpt,
            "target_tokens": target_tokens,
            "hard_max_tokens": hard_tokens,
            "estimated_tokens": estimated,
            "fit": fit,
        },
        "degradation": {
            "state": state,
            "overflow": overflow,
            "notes": notes,
        },
        "next_safe_action": action,
        "posture": "degraded" if action != "continue" else "continue",
        "sources": _source_entries(sources, inclusion),
        "open_items": _open_items_manifest(
            open_source,
            inclusion["open_items"],
            decoded_open_lines,
        ),
        "restoration": {
            "path": _exact_path(restoration_path),
            "sha256": restoration_sha,
            "bytes": len(restoration.encode("utf-8")),
            "estimated_tokens": estimated,
        },
    }
    validate_manifest(manifest)

    artifact_dir.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(restoration_path, restoration)
    manifest_text = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    _write_text_atomic(manifest_path, manifest_text)
    return ManualFoldArtifact(
        fold_id=fold_id,
        artifact_dir=artifact_dir,
        manifest_path=manifest_path,
        restoration_path=restoration_path,
        manifest_sha256=_sha256_text(manifest_text),
        restoration_sha256=restoration_sha,
        restoration_text=restoration,
        manifest=manifest,
    )


def _relative_to_chat(path: Path, chat_dir: Path) -> str:
    try:
        return path.expanduser().resolve().relative_to(chat_dir.expanduser().resolve()).as_posix()
    except ValueError as exc:
        raise ManualFoldError(f"fold artifact {path} escapes chat directory {chat_dir}") from exc


def write_pending_marker(
    chat_dir: Path, artifact: ManualFoldArtifact, *, now: float | None = None
) -> None:
    """Write the exactly-once pending restoration marker for an artifact."""
    _reject_symlink(manual_fold_root(chat_dir), "manual-fold root")
    marker = pending_path(chat_dir)
    _reject_symlink(marker, "pending manual-fold marker")
    created = artifact.manifest.get("created_at") or _iso_time(time.time() if now is None else now)
    data = {
        "schema": PENDING_SCHEMA,
        "chat_id": artifact.manifest["chat_id"],
        "fold_id": artifact.fold_id,
        "created_at": created,
        "manifest_path": _relative_to_chat(artifact.manifest_path, chat_dir),
        "manifest_sha256": artifact.manifest_sha256,
        "restoration_path": _relative_to_chat(artifact.restoration_path, chat_dir),
        "restoration_sha256": artifact.restoration_sha256,
        "lifecycle_state": "pending",
        "state_updated_at": created,
        "failure": "",
        "rearm_count": 0,
    }
    validate_pending(data)
    _write_text_atomic(
        marker,
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )


def _read_json(path: Path, label: str) -> dict[str, Any]:
    _reject_symlink(path, label)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ManualFoldError(f"{label} is missing at {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ManualFoldError(f"cannot read {label} at {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ManualFoldError(f"{label} is not a JSON object")
    return data


def _artifact_path(chat_dir: Path, relative: str, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ManualFoldError(f"{label} must be a non-empty relative path")
    if "\\" in relative:
        raise ManualFoldError(f"{label} must use relative POSIX separators")
    rel_path = Path(relative)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ManualFoldError(f"{label} must be a relative path without '..' traversal")
    chat_root = chat_dir.expanduser().resolve()
    cur = chat_root
    for part in rel_path.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ManualFoldError(f"{label} must not traverse or point to a symlink")
    folds_root = (chat_root / FOLDS_DIR).resolve(strict=False)
    path = (chat_root / rel_path).resolve(strict=False)
    try:
        path.relative_to(folds_root)
    except ValueError as exc:
        raise ManualFoldError(f"{label} escapes the manual-fold root directory") from exc
    if path == folds_root:
        raise ManualFoldError(f"{label} must point to a file inside the manual-fold root")
    return path


def read_pending_restoration(chat_dir: Path) -> PendingRestoration | None:
    """Read and validate the pending restoration bundle without consuming it."""
    _reject_symlink(manual_fold_root(chat_dir), "manual-fold root")
    marker_path = pending_path(chat_dir)
    _reject_symlink(marker_path, "pending manual-fold marker")
    if not marker_path.exists():
        return None
    data = _read_json(marker_path, "pending manual-fold marker")
    validate_pending(data)
    restoration_path = _artifact_path(chat_dir, str(data["restoration_path"]), "restoration path")
    manifest_path = _artifact_path(chat_dir, str(data["manifest_path"]), "manifest path")
    try:
        restoration_text = restoration_path.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ManualFoldError(f"cannot read pending restoration bundle: {exc}") from exc
    if _sha256_text(restoration_text) != data["restoration_sha256"]:
        raise ManualFoldError("pending restoration bundle digest mismatch")
    try:
        manifest_bytes = manifest_path.read_bytes()
    except OSError as exc:
        raise ManualFoldError(f"cannot read pending manifest: {exc}") from exc
    if hashlib.sha256(manifest_bytes).hexdigest() != data["manifest_sha256"]:
        raise ManualFoldError("pending manifest digest mismatch")
    try:
        manifest = json.loads(manifest_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManualFoldError(f"pending manifest is invalid JSON: {exc}") from exc
    validate_manifest(manifest)
    source_session_number = manifest["session"]["session_number"]
    source_session_id = manifest["session"]["session_id"]
    if isinstance(source_session_number, bool) or not isinstance(source_session_number, int):
        raise ManualFoldError("pending manifest source session number is not an integer")
    if not isinstance(source_session_id, str) or not source_session_id:
        raise ManualFoldError("pending manifest source session id is not a non-empty string")
    return PendingRestoration(
        fold_id=str(data["fold_id"]),
        created_at=str(data["created_at"]),
        manifest_path=manifest_path,
        restoration_path=restoration_path,
        manifest_sha256=str(data["manifest_sha256"]),
        restoration_sha256=str(data["restoration_sha256"]),
        restoration_text=restoration_text,
        source_session_number=source_session_number,
        source_session_id=source_session_id,
        lifecycle_state=str(data.get("lifecycle_state") or "pending"),
        failure=str(data.get("failure") or ""),
        rearm_count=int(data.get("rearm_count") or 0),
    )


def transition_pending_restoration(
    chat_dir: Path, fold_id: str, state: str, *, failure: str = "", rearm: bool = False
) -> None:
    """Transition a validated pending marker state atomically."""
    if state not in _PENDING_STATES:
        raise ManualFoldError(f"unsupported manual-fold lifecycle state {state!r}")
    _reject_symlink(manual_fold_root(chat_dir), "manual-fold root")
    marker = pending_path(chat_dir)
    _reject_symlink(marker, "pending manual-fold marker")
    data = _read_json(marker, "pending manual-fold marker")
    validate_pending(data)
    if data.get("fold_id") != fold_id:
        raise ManualFoldError("pending manual-fold marker changed while it was being transitioned")
    if data.get("schema") == PENDING_SCHEMA_V1:
        data.update({"schema": PENDING_SCHEMA, "rearm_count": 0})
    data["lifecycle_state"] = state
    data["state_updated_at"] = _iso_time(time.time())
    data["failure"] = failure
    if rearm:
        data["rearm_count"] = int(data.get("rearm_count") or 0) + 1
    validate_pending(data)
    _write_text_atomic(
        marker, json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def recover_pending_restoration(chat_dir: Path) -> PendingRestoration:
    """Explicitly re-arm an uncertain restoration after operator inspection."""
    pending = read_pending_restoration(chat_dir)
    if pending is None:
        raise ManualFoldError("no manual-fold restoration is available to recover")
    receipt_path = pending.manifest_path.parent / DELIVERY_NAME
    _reject_symlink(receipt_path, "manual-fold delivery receipt")
    if receipt_path.exists():
        receipt = _read_json(receipt_path, "manual-fold delivery receipt")
        if receipt.get("schema") != DELIVERY_SCHEMA:
            raise ManualFoldError("manual-fold delivery receipt schema is unsupported")
        if receipt.get("fold_id") == pending.fold_id and receipt.get("state") == "completed":
            try:
                pending_path(chat_dir).unlink(missing_ok=True)
            except OSError as exc:
                raise ManualFoldError(
                    f"manual-fold restoration {pending.fold_id} is already completed, "
                    f"but stale pending marker could not be removed: {exc}"
                ) from exc
            raise ManualFoldError(
                f"manual-fold restoration {pending.fold_id} was already completed; "
                "cleared stale pending marker instead of re-arming"
            )
    if pending.lifecycle_state != "uncertain":
        raise ManualFoldError("only an uncertain manual-fold restoration can be recovered")
    transition_pending_restoration(chat_dir, pending.fold_id, "pending", failure="", rearm=True)
    recovered = read_pending_restoration(chat_dir)
    if recovered is None or recovered.lifecycle_state != "pending":
        raise ManualFoldError("manual-fold restoration recovery did not produce a pending state")
    return recovered


def delivery_receipt_path(chat_dir: Path, manifest_relative: str) -> Path:
    """Return the delivery-receipt path beside a validated manifest."""
    path = _artifact_path(chat_dir, manifest_relative, "manifest path").parent / DELIVERY_NAME
    _reject_symlink(path, "manual-fold delivery receipt")
    return path


def write_delivery_receipt(
    chat_dir: Path, marker_data: dict[str, Any], state: str, *, failure: str = ""
) -> None:
    """Persist a compact terminal delivery receipt before removing a pending marker."""
    if state not in {"completed", "cancelled"}:
        raise ManualFoldError(f"unsupported manual-fold delivery receipt state {state!r}")
    receipt = {
        "schema": DELIVERY_SCHEMA,
        "chat_id": str(marker_data["chat_id"]),
        "fold_id": str(marker_data["fold_id"]),
        "created_at": _iso_time(time.time()),
        "state": state,
        "failure": failure,
        "rearm_count": int(marker_data.get("rearm_count") or 0),
        "manifest_sha256": str(marker_data["manifest_sha256"]),
        "restoration_sha256": str(marker_data["restoration_sha256"]),
    }
    path = delivery_receipt_path(chat_dir, str(marker_data["manifest_path"]))
    _write_text_atomic(
        path, json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def consume_pending_restoration(chat_dir: Path, fold_id: str) -> None:
    """Consume the pending marker, making restoration injection at-most-once."""
    _reject_symlink(manual_fold_root(chat_dir), "manual-fold root")
    marker = pending_path(chat_dir)
    _reject_symlink(marker, "pending manual-fold marker")
    if marker.exists():
        data = _read_json(marker, "pending manual-fold marker")
        validate_pending(data)
        if data.get("fold_id") != fold_id:
            raise ManualFoldError("pending manual-fold marker changed while it was being consumed")
        if str(data.get("lifecycle_state") or "pending") != "uncertain":
            raise ManualFoldError(
                "manual-fold completion requires an uncertain post-invocation marker"
            )
        write_delivery_receipt(chat_dir, data, "completed")
    try:
        marker.unlink(missing_ok=True)
    except OSError as exc:
        raise ManualFoldError(f"could not consume pending manual-fold marker: {exc}") from exc


def cancel_pending_restoration(chat_dir: Path) -> bool:
    """Remove any pending marker. Returns True when one existed."""
    _reject_symlink(manual_fold_root(chat_dir), "manual-fold root")
    marker = pending_path(chat_dir)
    _reject_symlink(marker, "pending manual-fold marker")
    existed = marker.exists()
    if existed:
        data = _read_json(marker, "pending manual-fold marker")
        validate_pending(data)
        if str(data.get("lifecycle_state") or "pending") != "pending":
            raise ManualFoldError(
                "only a not-yet-dispatched pending manual-fold marker can be cancelled"
            )
        write_delivery_receipt(chat_dir, data, "cancelled")
    try:
        marker.unlink(missing_ok=True)
    except OSError as exc:
        raise ManualFoldError(f"could not cancel pending manual-fold restoration: {exc}") from exc
    return existed


def manual_fold_status(chat_dir: Path) -> dict[str, Any]:
    """Inspect pending and latest fold artifacts without mutating them."""
    root = manual_fold_root(chat_dir)
    status: dict[str, Any] = {"pending": None, "last_fold": None, "errors": []}
    try:
        pending = read_pending_restoration(chat_dir)
    except ManualFoldError as exc:
        pending = None
        status["errors"].append(str(exc))
    if pending is not None:
        status["pending"] = {
            "fold_id": pending.fold_id,
            "created_at": pending.created_at,
            "restoration_path": str(pending.restoration_path),
            "restoration_sha256": pending.restoration_sha256,
            "lifecycle_state": pending.lifecycle_state,
            "failure": pending.failure,
            "rearm_count": pending.rearm_count,
        }

    if root.is_symlink():
        status["errors"].append("manual-fold root must not be a symlink")
        return status

    manifests = sorted(root.glob(f"*/{MANIFEST_NAME}")) if root.exists() else []
    if manifests:
        parsed: list[tuple[tuple[str, str], Path, dict[str, Any], str]] = []
        for manifest_file in manifests:
            if manifest_file.is_symlink() or manifest_file.parent.is_symlink():
                status["errors"].append(
                    f"manual-fold manifest must not be a symlink: {manifest_file}"
                )
                continue
            try:
                raw = manifest_file.read_bytes()
                manifest = json.loads(raw.decode("utf-8"))
                validate_manifest(manifest)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, ManualFoldError) as exc:
                status["errors"].append(
                    f"manual-fold manifest is invalid ({manifest_file.parent.name}): {exc}"
                )
                continue
            parsed.append(
                (
                    (str(manifest["created_at"]), str(manifest["fold_id"])),
                    manifest_file,
                    manifest,
                    hashlib.sha256(raw).hexdigest(),
                )
            )
        if parsed:
            _, latest, manifest, manifest_sha256 = max(parsed, key=lambda item: item[0])
            status["last_fold"] = {
                "fold_id": manifest["fold_id"],
                "created_at": manifest["created_at"],
                "session_number": manifest["session"]["session_number"],
                "degradation": manifest["degradation"],
                "next_safe_action": manifest["next_safe_action"],
                "manifest_path": str(latest),
                "manifest_sha256": manifest_sha256,
            }
            receipt_path = latest.parent / DELIVERY_NAME
            if receipt_path.is_symlink():
                status["errors"].append("manual-fold delivery receipt must not be a symlink")
            elif receipt_path.exists():
                try:
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                    if not isinstance(receipt, dict):
                        status["errors"].append("manual-fold delivery receipt is not a JSON object")
                    elif receipt.get("schema") == DELIVERY_SCHEMA:
                        status["delivery"] = receipt
                    else:
                        status["errors"].append(
                            "manual-fold delivery receipt schema is unsupported"
                        )
                except (OSError, json.JSONDecodeError) as exc:
                    status["errors"].append(f"manual-fold delivery receipt is invalid: {exc}")
    return status
