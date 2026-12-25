"""Security helpers used by both the gateway and the control service."""

from __future__ import annotations

import hashlib


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hash of an API key as lowercase hex.

    A fast hash is safe here because our keys are long and random. Passwords are
    guessable, so they would need a slow hash such as Argon2 instead.
    """
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
