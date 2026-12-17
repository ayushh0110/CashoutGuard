"""Email-domain lists (a sample; production would use a maintained feed).
"""

from __future__ import annotations

# Everyday consumer providers an honest user signs up with.
LEGIT_EMAIL_DOMAINS: tuple[str, ...] = (
    "gmail.com",
    "yahoo.com",
    "outlook.com",
    "icloud.com",
    "hotmail.com",
    "proton.me",
)

# Throwaway / disposable providers over-represented in multi-account abuse.
DISPOSABLE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "mailinator.com",
        "guerrillamail.com",
        "tempmail.io",
        "10minutemail.com",
        "trashmail.com",
        "sharklasers.com",
        "yopmail.com",
    }
)


def is_disposable(email_domain: str) -> bool:
    """True if email_domain is a known disposable provider."""
    return email_domain.lower() in DISPOSABLE_EMAIL_DOMAINS
