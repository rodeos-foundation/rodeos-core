# Security policy

## Supported deployment
RodeOS Camembert v1 is designed for a single-user local development environment bound to `127.0.0.1`. Do not expose it to a network or the internet.

## Reporting
Do not publish vulnerability details in a public issue. Report privately to the software maintainer through an agreed private channel. Include affected version, reproduction steps, impact and logs with secrets removed.

## Operational rules
- Keep API keys server-side; never commit `.env`.
- Keep backend bound to loopback.
- Restrict filesystem permissions on the data and audit directories.
- Back up the SQLite database and audit logs.
- Review dependency advisories before upgrades.
- Review all agent tools and permissions before enabling autonomous execution.
- Treat unknown security checks as unknown, not clean.

This project does not claim 21 CFR Part 11, GxP, ISO 27001 or other certification.
