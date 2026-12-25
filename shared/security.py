"""API key generation and SHA-256 hashing shared by gateway and control services.

``control/eval_hooks.py`` generates raw keys once and stores only their SHA-256 hash;
``gateway/auth.py`` hashes incoming Bearer tokens to look them up without storing raw keys.
"""

from __future__ import annotations

import hashlib


def hash_api_key(raw_key: str) -> str:
    """Return the SHA-256 hash of an API key as lowercase hex.

    A fast hash is safe here because our keys are long and random. Passwords are
    guessable, so they would need a slow hash such as Argon2 instead.
    """
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
