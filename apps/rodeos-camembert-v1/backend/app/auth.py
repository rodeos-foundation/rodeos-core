import secrets
from fastapi import Header, HTTPException
from .config import settings

def require_api_key(x_api_key: str | None = Header(default=None)):
    if not settings.api_key:
        raise HTTPException(status_code=503, detail="Protected operations disabled: configure RODEOS_API_KEY on the backend.")
    if not x_api_key or not secrets.compare_digest(x_api_key, settings.api_key):
        raise HTTPException(status_code=401, detail="Valid X-API-Key header required.")
    return "local-admin"
