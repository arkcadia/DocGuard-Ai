"""SSRF protection and URL validation for assistant endpoints."""

from __future__ import annotations

import ipaddress
import socket
from typing import Any
from urllib.parse import urlsplit, urlunsplit

ResolvedAddress = tuple[int, int, int, tuple[Any, ...]]

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_CGNAT_NETWORK = ipaddress.IPv4Network("100.64.0.0/10")
_NAT64_WELL_KNOWN_NETWORK = ipaddress.IPv6Network("64:ff9b::/96")
_NAT64_LOCAL_NETWORK = ipaddress.IPv6Network("64:ff9b:1::/48")


class SSRFError(ValueError):
    """Raised when an assistant URL violates SSRF security policy."""


def _validate_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    *,
    allow_localhost: bool,
    source: str,
) -> None:
    """Validate that an IP address is safe under the SSRF policy."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped

    if ip.is_loopback:
        if allow_localhost:
            return
        raise SSRFError(
            f"Loopback address {ip} ({source}) is blocked when allow_localhost=False"
        )

    if (
        ip.is_unspecified
        or ip.is_link_local
        or ip.is_private
        or ip.is_multicast
        or ip.is_reserved
        or (isinstance(ip, ipaddress.IPv6Address) and ip.is_site_local)
        or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NETWORK)
        or not ip.is_global
    ):
        raise SSRFError(
            f"Non-public IP address {ip} ({source}) is blocked by SSRF policy"
        )

    if isinstance(ip, ipaddress.IPv6Address):
        if ip.sixtofour is not None:
            _validate_ip(
                ip.sixtofour,
                allow_localhost=allow_localhost,
                source=f"6to4 embedded IPv4 in {ip} ({source})",
            )
        if ip.teredo is not None:
            server_ip, client_ip = ip.teredo
            _validate_ip(
                server_ip,
                allow_localhost=allow_localhost,
                source=f"Teredo server IPv4 in {ip} ({source})",
            )
            _validate_ip(
                client_ip,
                allow_localhost=allow_localhost,
                source=f"Teredo client IPv4 in {ip} ({source})",
            )
        if ip in _NAT64_LOCAL_NETWORK:
            raise SSRFError(
                f"Local-use NAT64 address {ip} ({source}) is blocked by SSRF policy"
            )
        if ip in _NAT64_WELL_KNOWN_NETWORK:
            embedded_v4 = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
            _validate_ip(
                embedded_v4,
                allow_localhost=allow_localhost,
                source=f"NAT64 embedded IPv4 in {ip} ({source})",
            )


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Return parsed IP if canonical literal, else None."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _is_obfuscated_ipv4(host: str) -> bool:
    """Detect non-canonical IPv4 forms accepted by socket.inet_aton."""
    try:
        socket.inet_aton(host)
    except OSError:
        return False
    return True


def resolve_and_validate_host(
    host: str,
    port: int,
    *,
    allow_localhost: bool = False,
) -> list[ResolvedAddress]:
    """Resolve a host (or validate an IP literal) and return validated socket targets."""
    host_norm = host.strip().lower().rstrip(".")
    if not host_norm:
        raise SSRFError("Assistant host must not be empty")

    if "%" in host_norm:
        raise SSRFError("IPv6 zone IDs ('%') are not allowed in assistant hosts")

    ip_literal = _parse_ip_literal(host_norm)
    if ip_literal is not None:
        _validate_ip(
            ip_literal,
            allow_localhost=allow_localhost,
            source=f"URL host {host_norm!r}",
        )
        if isinstance(ip_literal, ipaddress.IPv6Address):
            if ip_literal.ipv4_mapped is not None:
                return [
                    (
                        socket.AF_INET,
                        socket.SOCK_STREAM,
                        socket.IPPROTO_TCP,
                        (str(ip_literal.ipv4_mapped), port),
                    )
                ]
            return [
                (
                    socket.AF_INET6,
                    socket.SOCK_STREAM,
                    socket.IPPROTO_TCP,
                    (str(ip_literal), port, 0, 0),
                )
            ]
        return [
            (
                socket.AF_INET,
                socket.SOCK_STREAM,
                socket.IPPROTO_TCP,
                (str(ip_literal), port),
            )
        ]

    if ":" in host_norm:
        raise SSRFError(f"Invalid IPv6 host literal {host_norm!r}")
    if _is_obfuscated_ipv4(host_norm):
        raise SSRFError(
            f"Non-canonical or obfuscated IPv4 host {host_norm!r} is blocked by SSRF policy"
        )

    is_localhost_name = (
        host_norm == "localhost"
        or host_norm == "localhost.localdomain"
        or host_norm.endswith(".localhost")
    )
    if is_localhost_name and not allow_localhost:
        raise SSRFError(
            f"Localhost hostname {host_norm!r} is blocked when allow_localhost=False"
        )

    try:
        addrinfo = socket.getaddrinfo(
            host_norm,
            port,
            type=socket.SOCK_STREAM,
        )
    except (OSError, UnicodeError) as exc:
        raise SSRFError(f"DNS resolution failed for host {host_norm!r}: {exc}") from exc

    if not addrinfo:
        raise SSRFError(f"DNS resolution returned no addresses for host {host_norm!r}")

    resolved_targets: list[ResolvedAddress] = []
    seen_targets: set[tuple[int, tuple[Any, ...]]] = set()

    for entry in addrinfo:
        sockaddr = entry[4]
        if not sockaddr:
            raise SSRFError(f"DNS resolution returned empty sockaddr for host {host_norm!r}")
        raw_ip = str(sockaddr[0])
        has_scope = "%" in raw_ip
        ip_str = raw_ip.split("%", 1)[0] if has_scope else raw_ip
        try:
            resolved_ip = ipaddress.ip_address(ip_str)
        except ValueError as exc:
            raise SSRFError(
                f"DNS resolution returned invalid IP {raw_ip!r} for host {host_norm!r}"
            ) from exc

        if has_scope and not (resolved_ip.is_loopback and allow_localhost):
            raise SSRFError(
                f"Scoped IP address {raw_ip!r} from DNS for host {host_norm!r} is blocked"
            )

        _validate_ip(
            resolved_ip,
            allow_localhost=allow_localhost,
            source=f"DNS resolution of {host_norm!r} -> {raw_ip!r}",
        )

        sockaddr_tuple = tuple(sockaddr)
        af = int(entry[0])
        socktype = int(entry[1]) if entry[1] else socket.SOCK_STREAM
        proto = int(entry[2])
        dedup_key = (af, sockaddr_tuple)
        if dedup_key not in seen_targets:
            seen_targets.add(dedup_key)
            resolved_targets.append((af, socktype, proto, sockaddr_tuple))

    return resolved_targets


def _validate_resolved_dns(
    host_norm: str,
    lookup_port: int,
    *,
    allow_localhost: bool,
) -> None:
    """Resolve hostname via DNS and validate every returned address (fail closed)."""
    resolve_and_validate_host(
        host_norm,
        lookup_port,
        allow_localhost=allow_localhost,
    )


def validate_assistant_url(
    url: str,
    *,
    allow_localhost: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate an assistant base URL against SSRF risks and return normalized URL."""
    if not isinstance(url, str):
        raise SSRFError("Assistant URL must be a string")

    if not url or not url.strip():
        raise SSRFError("Assistant URL must not be empty")

    if any(ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise SSRFError("Assistant URL must not contain control characters")

    if "\\" in url:
        raise SSRFError("Assistant URL must not contain backslashes")

    cleaned = url.strip()
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise SSRFError(f"Invalid assistant URL: {exc}") from exc

    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise SSRFError(
            f"Unsupported URL scheme {parsed.scheme!r}; only http and https are allowed"
        )

    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise SSRFError("Assistant URL must not contain embedded userinfo or '@'")

    if any(ch.isspace() for ch in parsed.netloc):
        raise SSRFError("Assistant URL authority must not contain whitespace")

    try:
        port = parsed.port
    except ValueError as exc:
        raise SSRFError(f"Invalid port in assistant URL: {exc}") from exc

    if port == 0:
        raise SSRFError("Port 0 is not allowed in assistant URL")

    raw_host = parsed.hostname
    if not raw_host:
        raise SSRFError("Assistant URL must include a hostname")

    if "%" in raw_host:
        raise SSRFError("IPv6 zone IDs ('%') are not allowed in assistant URLs")

    if ":" in raw_host:
        if not raw_host.isascii():
            raise SSRFError("IPv6 hostname must be ASCII")
        host_norm = raw_host.lower()
    else:
        try:
            ascii_host = raw_host.encode("idna").decode("ascii")
            # Reject malformed Punycode/A-labels such as "xn--" or invalid codepoints.
            ascii_host.lower().encode("ascii").decode("idna")
        except UnicodeError as exc:
            raise SSRFError(f"Invalid or non-IDNA hostname {raw_host!r}: {exc}") from exc

        if any(
            ch in "/?#@[]:\\" or ch.isspace() or ord(ch) < 32 or ord(ch) == 127
            for ch in ascii_host
        ):
            raise SSRFError(
                f"Normalized hostname {ascii_host!r} contains disallowed characters"
            )

        host_norm = ascii_host.rstrip(".").lower()

    if not host_norm:
        raise SSRFError("Assistant URL must include a valid hostname")

    ip_literal = _parse_ip_literal(host_norm)
    if ip_literal is not None:
        _validate_ip(
            ip_literal,
            allow_localhost=allow_localhost,
            source=f"URL host {host_norm!r}",
        )
    elif ":" in host_norm:
        raise SSRFError(f"Invalid IPv6 host literal {host_norm!r}")
    elif _is_obfuscated_ipv4(host_norm):
        raise SSRFError(
            f"Non-canonical or obfuscated IPv4 host {host_norm!r} is blocked by SSRF policy"
        )
    else:
        is_localhost_name = (
            host_norm == "localhost"
            or host_norm == "localhost.localdomain"
            or host_norm.endswith(".localhost")
        )
        if is_localhost_name and not allow_localhost:
            raise SSRFError(
                f"Localhost hostname {host_norm!r} is blocked when allow_localhost=False"
            )

        if resolve_dns:
            lookup_port = port if port is not None else (443 if scheme == "https" else 80)
            _validate_resolved_dns(
                host_norm,
                lookup_port,
                allow_localhost=allow_localhost,
            )

    formatted_host = f"[{host_norm}]" if ":" in host_norm else host_norm
    normalized_netloc = f"{formatted_host}:{port}" if port is not None else formatted_host
    return urlunsplit((scheme, normalized_netloc, parsed.path, parsed.query, ""))
