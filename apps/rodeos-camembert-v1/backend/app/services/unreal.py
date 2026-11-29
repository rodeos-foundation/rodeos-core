from ..config import settings

def unreal_status():
    # Deliberately does not make a network call; no Unreal bridge is assumed to be running.
    return {"configured": bool(settings.unreal_base_url), "base_url": settings.unreal_base_url,
            "connection": "not_checked", "message": "Configure a versioned Unreal bridge endpoint and health contract before enabling simulation control."}
