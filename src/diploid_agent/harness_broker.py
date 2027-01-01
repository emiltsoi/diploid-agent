"""Ephemeral scoped credentials for harness-owned MCP broker callbacks."""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BrokerCredential:
    """Metadata bound to one issued scoped broker credential."""

    server_name: str
    chat_id: str
    scope: str
    token: str
    sender: str | None = None


class HarnessBrokerCredentialIssuer:
    """Issue and authenticate boot-lifetime scoped broker credentials.

    Credentials live only in harness process memory. They are intentionally
    small in number, so authentication iterates the issued set and uses
    constant-time comparison for each candidate rather than exposing a lookup
    oracle or persisting bearer material.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._credentials: dict[tuple[str, str, str], BrokerCredential] = {}

    def issue(
        self,
        *,
        server_name: str,
        chat_id: str,
        scope: str,
        sender: str | None = None,
    ) -> str:
        """Return the stable boot-lifetime credential for one exact scope key."""
        key = (server_name, chat_id, scope)
        with self._lock:
            existing = self._credentials.get(key)
            if existing is not None:
                return existing.token
            credential = BrokerCredential(
                server_name=server_name,
                chat_id=chat_id,
                scope=scope,
                sender=sender,
                token=secrets.token_urlsafe(32),
            )
            self._credentials[key] = credential
            return credential.token

    def authenticate(self, token: str | None, *, scope: str) -> BrokerCredential | None:
        """Return credential metadata when ``token`` matches ``scope`` exactly."""
        if not token:
            return None
        with self._lock:
            candidates = list(self._credentials.values())
        matched: BrokerCredential | None = None
        for credential in candidates:
            if credential.scope != scope:
                continue
            if secrets.compare_digest(credential.token, token):
                matched = credential
        return matched
