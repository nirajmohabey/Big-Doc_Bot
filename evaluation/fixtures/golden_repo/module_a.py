"""Helper utilities for the golden evaluation repo."""

def compute_checksum(data: bytes) -> int:
    """Return a trivial checksum for demonstration."""
    return sum(data) % 256
