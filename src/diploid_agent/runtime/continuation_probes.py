"""Closed-set probe names allowed in restart-continuation intent rows.

Execution is owned by the continuation runner; this module is only the shared
name registry so write-side validation and runner dispatch cannot drift apart.
"""

CONTINUATION_PROBE_NAMES = frozenset({"health_endpoint", "service_active", "mcp_tools_loaded"})
