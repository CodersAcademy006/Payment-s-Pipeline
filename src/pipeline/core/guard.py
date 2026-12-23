"""Fail-closed test-only guard (#38). Raises at startup if anything points at real money."""

from urllib.parse import urlparse

# ponytail: hosts are hardcoded; move to config when a second sandbox adapter lands (#76).
SANDBOX_HOSTS = frozenset({"localhost", "127.0.0.1", "sandbox.cashfree.com"})
TEST_KEY_PREFIXES = ("fake_", "rzp_test_", "sk_test_", "pk_test_")


def check_test_only(config):
    if config.get("ALLOW_LIVE"):
        raise RuntimeError("ALLOW_LIVE is set: this codebase is sandbox only")
    key = config.get("PROVIDER_API_KEY")
    if key and not key.startswith(TEST_KEY_PREFIXES):
        raise RuntimeError("PROVIDER_API_KEY is not a test key")
    url = config.get("PROVIDER_BASE_URL")
    if url and urlparse(url).hostname not in SANDBOX_HOSTS:
        raise RuntimeError("PROVIDER_BASE_URL host is not an allowlisted sandbox host")
