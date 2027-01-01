"""Build-time guard for executable components, including reused release assets.

The trust decision still belongs to the release reviewers and signatures.
These checks protect against accidental inclusion of unrelated project code,
unpacked packages, private keys or an installer in a native dependency.
"""
from pathlib import PurePosixPath
import re

_FORBIDDEN_NAMES = frozenset({
    "market.py", "platform_agent.c", "platform_network.rs", "desktop_bridge.rs",
    "overflow.c", "secrets.rs", "auth.ts", "platform.ts", "platformhttp.ts",
    "sharing.rs", "idletoken-platform-agent", "idletoken-platform-agent.exe",
    "idletoken-client", "idletoken-client.exe", "idletoken-coord", "idletoken-coord.exe",
    "desktop-market.json", "credentials.json", ".env", ".git", "node_modules", "__pycache__",
    "site-trust.json", "connection.json", "distribution.json", "device-key.pem", "site-key.pem",
    "device-cert.pem", "client-key.pem", "site-ca.key", "server.crt", "employee-token.json",
})
# Binary constants survive stripping. Check text, narrow and wide native literals.
_MARKERS = (
    "idletoken_synthetic_backend_test_only",
    "idletoken-platform-agent", "idletoken_overflow_", "idletoken_admission_",
    "idletoken_platform_", "idletoken_shared_", "idletoken_platform_jwt",
    "idletoken_managed_assist", "idletoken_overflow_key", "idletoken_overflow_url",
    "x-idletoken-kv-scope", "--market-version", "--market-socket", "--local-market",
    "/market/chat", "/market/tokenize", "/market/resources",
    "platform_agent_start", "platform_http", "assist_control", "secrets_load",
    "class desktoptransport", "class cacheboundary", "def relay_scope(",
    "enterprise_test_site_trust", "idletoken_enterprise_enrollment_token",
    "idletoken_site_private_key", "idletoken_device_private_key", "idletoken_agent_certificate",
)
_BLOCKED = re.compile(b"|".join(re.escape(s.encode("ascii")) for s in _MARKERS))
_PEM = re.compile(rb"-----begin [a-z0-9_ -]{0,48}private key-----")
_CREDENTIAL = re.compile(rb'"(?:deviceprivatekey|siteprivatekey|deviceenrollmenttoken|employeeaccesstoken)"\s*:\s*"[^"]+')
_SOURCE = re.compile(rb"\b(?:from|import)\s+(?:market|platform_agent|platform_network|sharing)\b")
_ARCHIVE = (b"PK\x03\x04", b"\x1f\x8b", b"7z\xbc\xaf\x27\x1c", b"\xfd7zXZ\x00")
_DEVICE_NAME = re.compile(r"^(?:con(?:in\$|out\$)?|aux|nul|prn|com[0-9]|lpt[0-9]) *(?:\.|$)", re.I)


def validate_name(name):
    if (not isinstance(name, str) or not name or len(name) > 512 or not name.isascii()
            or re.search(r'[\\:<>"|?*\x00-\x1f\x7f]', name)
            or any(not part or part in (".", "..") or part.casefold().endswith((" ", ".", ".it-cache"))
                   or _DEVICE_NAME.match(part) or part.casefold() in _FORBIDDEN_NAMES
                   for part in name.split("/"))
            or PurePosixPath(name).suffix.casefold() in {
                ".pyo", ".pyc", ".zip", ".gz", ".xz", ".7z", ".tar", ".egg", ".whl",
                ".pfx", ".key", ".p12", ".mobileprovision", ".deb", ".rpm", ".dmg", ".msi",
            }):
        raise ValueError("Unsafe or private component member")


class PayloadAudit:
    """One audit per file. Keep enough overlap to catch split literals."""
    def __init__(self, name):
        validate_name(name)
        self.name = name
        self.prefix = b""
        self.tail = b""

    def feed(self, data):
        if len(self.prefix) < 6:
            self.prefix = (self.prefix + data[:6])[:6]
            if self.prefix.startswith(_ARCHIVE):
                raise ValueError("Nested archive in component " + self.name)
        block = self.tail + data
        plain = block.lower().replace(b"\x00", b"")
        if (_BLOCKED.search(plain) or _PEM.search(plain) or _CREDENTIAL.search(plain)
                or self.name.lower().endswith(".py") and _SOURCE.search(plain)):
            raise ValueError("Private content in component " + self.name)
        self.tail = block[-256:]


def validate_public_file(name: str, data: bytes) -> None:
    PayloadAudit(str(name)).feed(data)
