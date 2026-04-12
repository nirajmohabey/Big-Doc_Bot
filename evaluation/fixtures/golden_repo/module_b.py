"""Uses module_a checksum in a small pipeline."""

from module_a import compute_checksum


def process_payload(raw: bytes) -> int:
    return compute_checksum(raw) + 1
