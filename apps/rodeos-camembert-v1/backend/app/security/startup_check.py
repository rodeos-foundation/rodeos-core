import os, stat, sys, subprocess, shutil
from pathlib import Path
from ..config import settings
from ..schemas import Finding, SecurityReport


def run_startup_check() -> SecurityReport:
    findings: list[Finding] = []
    def add(id, severity, status, title, detail, recommendation):
        findings.append(Finding(id=id,severity=severity,status=status,title=title,detail=detail,recommendation=recommendation))

    loopback = settings.host in {"127.0.0.1", "::1", "localhost"}
    if loopback:
        add("NET-001","info","pass","Backend bound to loopback",f"Host is {settings.host}; requests are limited to this machine.","Keep loopback binding for local single-user installations.")
    else:
        add("NET-001","critical","fail","Backend exposed beyond this machine",f"Host is {settings.host}.","Set RODEOS_HOST=127.0.0.1. Remote deployment requires TLS, strong authentication, firewalling and a deployment review.")

    if settings.env.lower() == "production" and len(settings.api_key) < 32:
        add("AUTH-001","critical","fail","Production API key is missing or weak","Production requires an API key of at least 32 characters.","Set a randomly generated secret in the server environment; never put it in frontend code.")
    elif settings.env.lower() != "production" and not settings.api_key:
        add("AUTH-001","medium","warning","Development API key not configured","Read-only local development is available; mutation endpoints will be unavailable without a key.","Set RODEOS_API_KEY before enabling protected operations.")
    else:
        add("AUTH-001","info","pass","API key configuration present","A configured key meets the minimum length check.","Keep the key server-side and rotate it if exposed.")

    if settings.env.lower() == "production" and settings.origins == ["*"]:
        add("WEB-001","critical","fail","Wildcard CORS is forbidden","A wildcard origin is configured.","List only trusted frontend origins.")
    else:
        add("WEB-001","info","pass","CORS allowlist configured",f"Configured origins: {len(settings.origins)}.","Review allowed origins before remote deployment.")

    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.audit_dir.mkdir(parents=True, exist_ok=True)
        probe = settings.audit_dir / ".write-test"
        probe.write_text("ok", encoding="utf-8"); probe.unlink()
        add("DATA-001","info","pass","Data and audit directories writable",str(settings.data_dir.resolve()),"Restrict filesystem access to the RodeOS service account and back up research data.")
    except Exception as exc:
        add("DATA-001","critical","fail","Data or audit directory unavailable",str(exc),"Fix directory permissions and ensure audit storage is writable.")

    if settings.run_dependency_audit:
        if shutil.which("pip-audit") is None:
            add("DEP-001","high","unknown","Dependency audit unavailable","pip-audit executable was not found on PATH.","Install pip-audit in the backend environment and rerun the check.")
        else:
            try:
                result = subprocess.run([sys.executable,"-m","pip_audit","-l"],capture_output=True,text=True,timeout=45)
                if result.returncode == 0:
                    add("DEP-001","info","pass","Installed dependency audit passed",(result.stdout or "No known vulnerabilities reported.")[-1200:],"Repeat dependency audits during updates and CI.")
                else:
                    add("DEP-001","high","warning","Dependency audit reported issues",(result.stdout+result.stderr)[-2000:],"Review each advisory and upgrade or pin a safe dependency version.")
            except subprocess.TimeoutExpired:
                add("DEP-001","medium","unknown","Dependency audit timed out","The audit exceeded 45 seconds.","Run pip-audit manually and check network access.")
            except Exception as exc:
                add("DEP-001","medium","unknown","Dependency audit could not complete",str(exc),"Run pip-audit manually in the backend environment.")
    else:
        add("DEP-001","medium","unknown","Dependency audit not run","RODEOS_RUN_DEPENDENCY_AUDIT is false. This is not evidence that dependencies are safe.","Set RODEOS_RUN_DEPENDENCY_AUDIT=true or run pip-audit manually.")

    critical = any(f.status == "fail" and f.severity == "critical" for f in findings)
    unknown = any(f.status == "unknown" for f in findings)
    warning = any(f.status == "warning" or f.severity in {"high","medium"} and f.status != "pass" for f in findings)
    overall = "blocked" if critical else "unknown" if unknown and not warning else "warning" if warning or unknown else "pass"
    return SecurityReport(overall=overall,startup_allowed=not critical,findings=findings)
