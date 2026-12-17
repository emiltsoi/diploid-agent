"""receipt/1 support — shared store accessor for the harness process.

The receipt store lives in THIS process (ingress + turn lifecycle write
it); the diploid-mesh MCP subprocess sees it only through
``/mesh/receipt/status``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def mesh_receipt_store(config: Any, sessions_root: Path | str) -> Any | None:
    """Return the shared receipt/1 store for this harness, or None.

    ``diploid_mesh.receipts.get_store`` caches by (root, agent) so the
    ingress handler, turn pipeline and status endpoint all share one
    in-process store (and one in-memory failure floor).
    """
    mesh_cfg = getattr(getattr(config, "harness", None), "mesh", None)
    rc = getattr(mesh_cfg, "receipt", None)
    if mesh_cfg is None or not getattr(mesh_cfg, "enabled", False):
        return None
    if not getattr(rc, "enabled", False):
        return None
    try:
        from diploid_mesh.receipts import get_store

        root = getattr(rc, "receipts_dir", None)
        if root is None:
            # expanduser first — get_store keys on the resolved path and the
            # ingress side computes this from the already-expanded runtime root.
            root = Path(sessions_root).expanduser().parent / "mesh-receipts"
        return get_store(Path(root), mesh_cfg.agent_name or "diploid-0")
    except Exception:
        logger.exception("receipt store unavailable")
        return None


def mesh_receipt_status(config: Any, sessions_root: Path | str) -> dict:
    """Status payload for ``GET /mesh/receipt/status``."""
    store = mesh_receipt_store(config, sessions_root)
    if store is None:
        return {"enabled": False, "protocol": "off"}
    return {
        "enabled": True,
        "protocol": "receipt/1",
        "endpoint": "/mesh/receipt",
        "receipt_write_failures": store.write_failures,
        "last_failure_at": store.last_failure_at,
    }


def mesh_receipt_clear_failures(config: Any, sessions_root: Path | str) -> dict:
    """Clear the failure marker (durable first, then in-memory)."""
    store = mesh_receipt_store(config, sessions_root)
    if store is None:
        return {"ok": False, "error": "receipt store not enabled"}
    ok, err = store.clear_failures()
    out = {"ok": ok, "receipt_write_failures": store.write_failures}
    if err:
        out["error"] = err
    return out


def reconcile_receipts(config: Any, sessions_root: Path | str, pending_ids: set[str]) -> int:
    """Startup reconciliation (A3): runs ONCE, after the wake queue is loaded.

    - latest row ``turn_started``      -> ``turn_aborted`` (inherits session)
    - latest row ``delivered`` (kind=message) with no backing pending/leased
      wake -> ``turn_aborted`` (session null — lost before any session)
    - ``kind=dsn`` delivered rows are terminal by design — exempt.
    """
    store = mesh_receipt_store(config, sessions_root)
    if store is None:
        return 0
    written = 0
    try:
        from diploid_mesh.receipts import (
            DELIVERED,
            KIND_DSN,
            KIND_MESSAGE,
            TURN_ABORTED,
            TURN_STARTED,
            make_row,
        )

        for mid, row in store.latest_rows().items():
            if row.get("kind") == KIND_DSN:
                continue
            state = row.get("state")
            if state == TURN_STARTED:
                session = row.get("session")
            elif state == DELIVERED and mid not in pending_ids:
                session = None
            else:
                continue
            if store.append(
                make_row(
                    message_id=mid,
                    target_agent=row.get("target_agent") or "",
                    state=TURN_ABORTED,
                    session=session,
                    sender=row.get("sender") or "",
                    reply=row.get("reply") or "no",
                    ref=row.get("ref"),
                    kind=row.get("kind") or KIND_MESSAGE,
                )
            ):
                written += 1
    except Exception:
        logger.exception("receipt reconcile failed")
    return written
