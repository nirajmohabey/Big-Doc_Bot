"""Authentication and owner namespaces for the optional full analysis API."""

import hashlib
import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException

from configs.settings import Settings, get_settings


def operator(x_analysis_key: str | None = Header(default=None)) -> str:
    keys = get_settings().analysis_keys
    if not keys:
        raise HTTPException(503, "Analysis is disabled until operator keys are configured.")
    for name, secret in keys.items():
        token = secret.get_secret_value()
        if name and len(token) >= 32 and hmac.compare_digest(token.encode(), (x_analysis_key or "").encode()):
            return hashlib.sha256(name.encode()).hexdigest()
    raise HTTPException(401, "An analysis key is required.")


Operator = Annotated[str, Depends(operator)]


def operator_settings(owner: str) -> Settings:
    return get_settings().for_operator(owner)
