#!/usr/bin/env python3
"""Active watchdog: polls /health, attempts rollback, records incidents, then restarts."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from typing import Any

import httpx

from diploid_agent.runtime.restart import _service_backend, _validate_unit_name


def _call(
    method: str,
    url: str,
    headers: dict[str, str],
    json_body: dict[str, Any] | None = None,
    *,
    client: httpx.Client | None = None,
    allow_status: tuple[int, ...] = (),
) -> dict[str, Any] | None:
    try:
        if client is not None:
            resp = client.request(method, url, headers=headers, json=json_body, timeout=10.0)
        elif method == "GET":
            resp = httpx.get(url, headers=headers, timeout=10.0)
        else:
            resp = httpx.post(url, headers=headers, json=json_body, timeout=10.0)
        if not resp.is_success and resp.status_code not in allow_status:
            print(
                f"watchdog {method} {url} failed with HTTP {resp.status_code}",
                file=sys.stderr,
            )
            return None
        return resp.json()
    except Exception as exc:  # noqa: BLE001
        print(f"watchdog {method} {url} error: {exc}", file=sys.stderr)
        return None


def _plugins_unhealthy(health: dict[str, Any] | None) -> bool:
    """Return True only when /health explicitly reports unhealthy plugins."""
    if not isinstance(health, dict):
        return False
    components = health.get("components")
    if not isinstance(components, dict):
        return False
    plugins = components.get("plugins")
    if not isinstance(plugins, dict):
        return False
    return plugins.get("healthy") is False


def _build_restart_command(service_name: str, *, use_user: bool) -> list[str]:
    """Build a platform-appropriate immediate restart command."""
    backend = _service_backend()
    target = backend.resolve(service_name, {})
    _validate_unit_name(target)
    if backend.name == "launchd":
        return ["launchctl", "kickstart", "-k", backend._target(target)]
    if backend.name == "windows-service":
        return [
            "powershell",
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-Command",
            f"Restart-Service -Name '{target}' -Force",
        ]
    cmd = ["systemctl"]
    if use_user:
        cmd.append("--user")
    cmd.extend(["restart", target])
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--harness-url", default="http://127.0.0.1:4003")
    parser.add_argument("--service-name", default="diploid-agent")
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--failure-threshold", type=int, default=3)
    parser.add_argument("--rollback-steps", type=int, default=1)
    parser.add_argument("--max-restarts", type=int, default=5)
    parser.add_argument("--backoff-base", type=float, default=15.0)
    parser.add_argument("--backoff-max", type=float, default=300.0)
    parser.add_argument("--api-key")
    parser.add_argument("--user", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    headers = {"X-API-Key": args.api_key} if args.api_key else {}
    base = args.harness_url.rstrip("/")
    fail_count = 0
    restart_count = 0
    next_restart_at = 0.0
    cap_logged = False

    with httpx.Client(timeout=10.0) as client:
        while True:
            health = _call("GET", f"{base}/health", headers, client=client, allow_status=(503,))
            if health and health.get("status") == "ok":
                fail_count = 0
                restart_count = 0
                next_restart_at = 0.0
                cap_logged = False
            else:
                fail_count += 1

            if fail_count >= args.failure_threshold:
                # Only roll back plugin config when plugins themselves report unhealthy.
                if _plugins_unhealthy(health):
                    _call(
                        "POST",
                        f"{base}/config/rollback",
                        headers,
                        {"steps": args.rollback_steps},
                        client=client,
                    )
                    time.sleep(args.poll_interval)
                    health = _call(
                        "GET", f"{base}/health", headers, client=client, allow_status=(503,)
                    )
                    if health and health.get("status") == "ok":
                        _call(
                            "POST",
                            f"{base}/plugin-incidents",
                            headers,
                            {
                                "plugin": "harness",
                                "phase": "watchdog",
                                "error": "Rolled back to restore health",
                                "action": "rollback",
                            },
                            client=client,
                        )
                        fail_count = 0
                        restart_count = 0
                        next_restart_at = 0.0
                        cap_logged = False
                        continue

                if args.max_restarts > 0 and restart_count >= args.max_restarts:
                    if not cap_logged:
                        print(
                            f"watchdog reached max consecutive restarts ({args.max_restarts}) "
                            f"for {args.service_name}; waiting for recovery",
                            file=sys.stderr,
                        )
                        cap_logged = True
                    time.sleep(args.poll_interval)
                    continue

                now = time.monotonic()
                if now < next_restart_at:
                    time.sleep(args.poll_interval)
                    continue

                # Record the incident, then restart the service.
                _call(
                    "POST",
                    f"{base}/plugin-incidents",
                    headers,
                    {
                        "plugin": "harness",
                        "phase": "watchdog",
                        "error": f"Health failed {fail_count} times",
                        "action": "restart",
                    },
                    client=client,
                )
                try:
                    cmd = _build_restart_command(args.service_name, use_user=args.user)
                    subprocess.run(cmd, check=True, timeout=30)
                except Exception as exc:  # noqa: BLE001
                    print(f"watchdog failed to restart {args.service_name}: {exc}", file=sys.stderr)
                restart_count += 1
                cooldown = min(args.backoff_max, args.backoff_base * (2 ** (restart_count - 1)))
                next_restart_at = time.monotonic() + cooldown
                fail_count = 0
            time.sleep(args.poll_interval)


if __name__ == "__main__":
    raise SystemExit(main())
