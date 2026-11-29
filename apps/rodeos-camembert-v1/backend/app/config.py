from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RODEOS_", env_file=".env", extra="ignore")
    host: str = "127.0.0.1"
    port: int = 8001
    env: str = "development"
    api_key: str = ""
    data_dir: Path = Path("./data")
    audit_dir: Path = Path("./data/audit")
    run_dependency_audit: bool = False
    allowed_origins: str = "http://127.0.0.1:5173,http://localhost:5173"
    unreal_base_url: str = "http://127.0.0.1:8010"
    @property
    def origins(self) -> list[str]:
        return [x.strip() for x in self.allowed_origins.split(",") if x.strip()]

settings = Settings()
