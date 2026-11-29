from app.security.startup_check import run_startup_check

if __name__ == "__main__":
    report = run_startup_check()
    print(report.model_dump_json(indent=2))
    raise SystemExit(0 if report.startup_allowed else 2)
