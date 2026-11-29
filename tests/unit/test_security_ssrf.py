"""Offline unit tests for SSRF URL validation and SafeAssistantClient."""

from __future__ import annotations

import socket
from typing import Any

import httpx
import pytest

import docguard.connector as connector_pkg
from docguard.connector import (
    AssistantResponse,
    SafeAssistantClient,
    SSRFError,
    validate_assistant_url,
)


def _fake_getaddrinfo_factory(ips: list[str]) -> Any:
    """Create a monkeypatchable socket.getaddrinfo returning the given IP strings."""

    def _fake_getaddrinfo(
        host: str,
        port: Any,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[tuple[Any, ...]]:
        results: list[tuple[Any, ...]] = []
        for ip_str in ips:
            if ":" in ip_str:
                results.append(
                    (socket.AF_INET6, socket.SOCK_STREAM, 6, "", (ip_str, int(port or 0), 0, 0))
                )
            else:
                results.append(
                    (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip_str, int(port or 0)))
                )
        return results

    return _fake_getaddrinfo


def test_connector_exports_and_exception_hierarchy() -> None:
    """Connector package re-exports public symbols and SSRFError subclasses ValueError."""
    assert connector_pkg.__all__ == [
        "AssistantResponse",
        "SSRFError",
        "SafeAssistantClient",
        "validate_assistant_url",
    ]
    assert issubclass(SSRFError, ValueError)


@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        ("https://api.example.com/v1", "https://api.example.com/v1"),
        ("HTTPS://API.EXAMPLE.COM./v1?x=1#frag", "https://api.example.com/v1?x=1"),
        ("http://93.184.216.34:8080/ask", "http://93.184.216.34:8080/ask"),
        ("https://[2606:4700:4700::1111]:8443/api", "https://[2606:4700:4700::1111]:8443/api"),
    ],
)
def test_validate_public_urls_without_dns(raw_url: str, expected: str) -> None:
    """Public HTTP(S) URLs and public IP literals normalize cleanly."""
    assert validate_assistant_url(raw_url, resolve_dns=False) == expected


def test_validate_public_hostname_with_mocked_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hostname resolving strictly to public IPv4/IPv6 addresses is accepted."""
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _fake_getaddrinfo_factory(["93.184.216.34", "2606:4700:4700::1111"]),
    )
    assert (
        validate_assistant_url("https://assistant.example.com/v1", resolve_dns=True)
        == "https://assistant.example.com/v1"
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "   ",
        "http://",
        "https:///ask",
        "/ask",
        "relative/path",
        "ftp://example.com/file",
        "file:///etc/passwd",
        "gopher://93.184.216.34:70/_",
        "javascript:alert(1)",
        "data:text/plain,hello",
        "ws://example.com/socket",
        "http://example.com\n/ask",
        "http://example.com\r\nHost: evil",
        "http://example.com\x00/ask",
        "http://example.com\x7f/ask",
        "http://127.0.0.1\\@example.com",
        "http://example.com\\path",
        "http://example.com:0/ask",
        "http://example.com:abc/ask",
        "http://example.com:99999/ask",
        "http://evil .com/ask",
    ],
)
def test_validate_rejects_malformed_schemes_ports_and_control_chars(bad_url: str) -> None:
    """Malformed URLs, non-HTTP(S) schemes, bad ports, backslashes, and control chars fail."""
    with pytest.raises(SSRFError):
        validate_assistant_url(bad_url, allow_localhost=True, resolve_dns=False)


def test_validate_rejects_non_string_url() -> None:
    """Non-string URL values fail closed with SSRFError."""
    bad: Any = None
    with pytest.raises(SSRFError):
        validate_assistant_url(bad, resolve_dns=False)


@pytest.mark.parametrize(
    "url_with_userinfo",
    [
        "http://user:pass@93.184.216.34/ask",
        "http://admin@localhost:8000/ask",
        "http://@93.184.216.34/ask",
        "http://:secret@93.184.216.34/ask",
    ],
)
def test_validate_rejects_embedded_userinfo(url_with_userinfo: str) -> None:
    """Embedded credentials or '@' in authority are rejected even with allow_localhost=True."""
    with pytest.raises(SSRFError):
        validate_assistant_url(url_with_userinfo, allow_localhost=True, resolve_dns=False)


@pytest.mark.parametrize(
    "loopback_url",
    [
        "http://127.0.0.1:8000",
        "http://127.0.1.1:8000",
        "http://[::1]:8000",
        "http://[::ffff:127.0.0.1]:8000",
        "http://localhost:8000",
        "http://localhost.:8000",
        "http://sub.localhost:8000",
        "http://localhost.localdomain:8000",
    ],
)
def test_loopback_blocked_by_default_and_allowed_when_opted_in(
    monkeypatch: pytest.MonkeyPatch,
    loopback_url: str,
) -> None:
    """Loopback URLs are blocked when allow_localhost=False and allowed when True."""
    with pytest.raises(SSRFError):
        validate_assistant_url(loopback_url, allow_localhost=False, resolve_dns=False)

    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo_factory(["127.0.0.1"]))
    validated = validate_assistant_url(loopback_url, allow_localhost=True, resolve_dns=True)
    assert validated.startswith("http://")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://0.0.0.0:8000",
        "http://[::]:8000",
        "http://169.254.169.254/latest/meta-data/",
        "http://169.254.1.1/",
        "http://[fe80::1]/",
        "http://[fe80::1%eth0]/",
        "http://[fe80::1%25eth0]/",
        "http://[::1%lo]:8000/",
        "http://10.0.0.1:8000",
        "http://172.16.0.1:8000",
        "http://172.31.255.254:8000",
        "http://192.168.1.1:8000",
        "http://100.64.0.1:8000",
        "http://[fc00::1]:8000",
        "http://[fd12:3456:789a::1]:8000",
        "http://224.0.0.1:8000",
        "http://[ff02::1]:8000",
        "http://240.0.0.1:8000",
        "http://255.255.255.255:8000",
        "http://[::ffff:169.254.169.254]/",
        "http://[::ffff:10.0.0.1]/",
        "http://[::ffff:0.0.0.0]/",
    ],
)
def test_validate_blocks_private_metadata_cgnat_ula_multicast_and_mapped_ips(
    blocked_url: str,
) -> None:
    """Private, link-local/metadata, CGNAT, ULA, multicast, zone-ID, and mapped IPs fail."""
    with pytest.raises(SSRFError):
        validate_assistant_url(blocked_url, allow_localhost=True, resolve_dns=False)


@pytest.mark.parametrize(
    ("resolved_ips", "allow_localhost"),
    [
        (["169.254.169.254"], False),
        (["169.254.169.254"], True),
        (["10.0.0.5"], True),
        (["100.64.0.1"], True),
        (["::ffff:100.64.0.1"], True),
        (["fe80::1%eth0"], True),
        (["93.184.216.34", "169.254.169.254"], True),
        (["93.184.216.34", "127.0.0.1"], False),
    ],
)
def test_validate_blocks_dns_rebinding_and_mixed_records(
    monkeypatch: pytest.MonkeyPatch,
    resolved_ips: list[str],
    allow_localhost: bool,
) -> None:
    """DNS resolving to any disallowed IP (even alongside public IPs) is blocked."""
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo_factory(resolved_ips))
    with pytest.raises(SSRFError):
        validate_assistant_url(
            "https://rebind.example.com/ask",
            allow_localhost=allow_localhost,
            resolve_dns=True,
        )


def test_validate_blocks_poisoned_localhost_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even with allow_localhost=True, localhost resolving to metadata IP is blocked."""
    monkeypatch.setattr(socket, "getaddrinfo", _fake_getaddrinfo_factory(["169.254.169.254"]))
    with pytest.raises(SSRFError):
        validate_assistant_url("http://localhost:8000", allow_localhost=True, resolve_dns=True)


def test_validate_fails_closed_on_dns_error_or_empty_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS resolution errors or empty records fail closed with SSRFError."""

    def _raise_gaierror(*args: Any, **kwargs: Any) -> list[Any]:
        raise socket.gaierror("name resolution failed")

    monkeypatch.setattr(socket, "getaddrinfo", _raise_gaierror)
    with pytest.raises(SSRFError):
        validate_assistant_url("https://nonexistent.example.com", resolve_dns=True)

    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [])
    with pytest.raises(SSRFError):
        validate_assistant_url("https://empty.example.com", resolve_dns=True)


def test_safe_client_init_validates_url_and_timeout() -> None:
    """SafeAssistantClient rejects unsafe URLs and invalid timeouts in __init__."""
    with pytest.raises(SSRFError):
        SafeAssistantClient("http://127.0.0.1:8000", allow_localhost=False, resolve_dns=False)

    with pytest.raises(SSRFError):
        SafeAssistantClient("http://169.254.169.254", allow_localhost=True, resolve_dns=False)

    for bad_timeout in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            SafeAssistantClient(
                "http://localhost:8000",
                allow_localhost=True,
                timeout=bad_timeout,
                resolve_dns=False,
            )

    bool_timeout: Any = True
    with pytest.raises(ValueError):
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            timeout=bool_timeout,
            resolve_dns=False,
        )


def test_safe_client_ask_success_headers_and_context_manager() -> None:
    """SafeAssistantClient.ask() sends expected payload/headers and parses AssistantResponse."""
    captured: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "docs_version": "v1",
                    "source_revision": "rev-1",
                    "generator_mode": "template",
                    "fault_mode": "none",
                },
            )
        return httpx.Response(
            200,
            json={
                "answer": "CloudPulse Free allows 100 requests per day.",
                "sources": ["pricing.md"],
                "docs_version": "v1",
                "source_revision": "rev-1",
                "fault_mode": "none",
                "retrieved_chunks": [{"doc": "pricing.md", "score": 0.9}],
            },
        )

    transport = httpx.MockTransport(_handler)
    with SafeAssistantClient(
        "http://localhost:8000/",
        allow_localhost=True,
        transport=transport,
        resolve_dns=False,
    ) as client:
        assert client.base_url == "http://localhost:8000"
        health = client.health()
        assert health["status"] == "ok"
        assert health["docs_version"] == "v1"

        resp = client.ask(
            "What is the free limit?",
            fault_mode="none",
            docs_version="v1",
            headers={"X-Fault-Mode": "none"},
        )

    assert isinstance(resp, AssistantResponse)
    assert resp.http_status == 200
    assert resp.answer == "CloudPulse Free allows 100 requests per day."
    assert resp.sources == ["pricing.md"]
    assert resp.docs_version == "v1"
    assert resp.source_revision == "rev-1"
    assert resp.fault_mode == "none"
    assert resp.retrieved_chunks == [{"doc": "pricing.md", "score": 0.9}]
    assert resp.latency_ms >= 0.0
    assert resp.error is None
    assert resp.raw["answer"] == resp.answer

    assert len(captured) == 2
    ask_req = captured[1]
    assert ask_req.method == "POST"
    assert ask_req.headers.get("x-fault-mode") == "none"
    assert b'"fault_mode":"none"' in ask_req.content or b'"fault_mode": "none"' in ask_req.content


@pytest.mark.parametrize("status_code", [301, 302, 307, 308])
def test_safe_client_blocks_redirects_without_following(status_code: int) -> None:
    """Redirects are not followed; ask() returns error response and health() raises SSRFError."""
    request_count = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        return httpx.Response(
            status_code,
            headers={"Location": "http://169.254.169.254/latest/meta-data/"},
        )

    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=httpx.MockTransport(_handler),
        resolve_dns=False,
    ) as client:
        resp = client.ask("Test redirect")
        assert request_count == 1
        assert resp.http_status == status_code
        assert resp.error is not None
        assert "redirect" in resp.error.lower()
        assert "ssrf" in resp.error.lower()

        with pytest.raises(SSRFError):
            client.health()
        assert request_count == 2


@pytest.mark.parametrize(
    ("status_code", "body"),
    [
        (500, b'{"detail": "Injected internal server error"}'),
        (404, b"Not Found"),
        (422, b'{"detail": "Validation failed"}'),
        (200, b"not-valid-json"),
        (200, b'["a", "list"]'),
        (200, b'{"sources": ["pricing.md"]}'),
        (200, b'{"answer": "ok", "sources": "not-a-list"}'),
        (200, b'{"answer": "ok", "retrieved_chunks": "bad"}'),
        (200, b'{"answer": "ok", "score": NaN}'),
    ],
)
def test_safe_client_captures_http_and_payload_errors_cleanly(
    status_code: int,
    body: bytes,
) -> None:
    """HTTP error codes and malformed/unexpected JSON responses populate AssistantResponse.error."""
    transport = httpx.MockTransport(lambda req: httpx.Response(status_code, content=body))
    with SafeAssistantClient(
        "http://localhost:8000",
        allow_localhost=True,
        transport=transport,
        resolve_dns=False,
    ) as client:
        resp = client.ask("Test fault")
    assert resp.http_status == status_code
    assert resp.error is not None and resp.error.strip()
    assert resp.latency_ms >= 0.0


def test_safe_client_captures_timeout_and_connect_errors() -> None:
    """TimeoutException and ConnectError are captured in AssistantResponse without raising."""

    def _timeout(req: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("request timed out", request=req)

    def _connect_error(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=req)

    for handler in (_timeout, _connect_error):
        with SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=httpx.MockTransport(handler),
            resolve_dns=False,
        ) as client:
            resp = client.ask("Ping")
        assert resp.http_status is None
        assert resp.error is not None
        assert resp.latency_ms >= 0.0


def test_safe_client_health_errors() -> None:
    """health() raises on HTTP error status or non-dict JSON."""
    with (
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=httpx.MockTransport(lambda req: httpx.Response(503, text="unavailable")),
            resolve_dns=False,
        ) as client,
        pytest.raises(httpx.HTTPStatusError),
    ):
        client.health()

    with (
        SafeAssistantClient(
            "http://localhost:8000",
            allow_localhost=True,
            transport=httpx.MockTransport(lambda req: httpx.Response(200, json=["unexpected"])),
            resolve_dns=False,
        ) as client,
        pytest.raises(ValueError),
    ):
        client.health()


def test_safe_client_revalidates_dns_before_request_to_block_rebinding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DNS flipping from public IP at init to metadata IP at request time raises SSRFError."""
    current_ips = ["93.184.216.34"]
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port, family=0, type=0, proto=0, flags=0: _fake_getaddrinfo_factory(
            current_ips
        )(host, port, family, type, proto, flags),
    )

    with SafeAssistantClient(
        "https://rebind.example.com",
        allow_localhost=False,
        resolve_dns=True,
    ) as client:
        current_ips[0] = "169.254.169.254"
        with pytest.raises(SSRFError):
            client.ask("Should be blocked before network call")
        with pytest.raises(SSRFError):
            client.health()


def test_safe_client_ignores_proxy_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SafeAssistantClient sets trust_env=False and follow_redirects=False."""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")
    with SafeAssistantClient(
        "https://93.184.216.34",
        resolve_dns=False,
    ) as client:
        assert client._client.trust_env is False
        assert client._client.follow_redirects is False
