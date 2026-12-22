# DSPy System Admin Agent (`dspy-system-admin` v2.0.0)

A **server-first, least-privilege, self-healing Linux administration agent** built with **DSPy 3.5**, **Pydantic v2**, deterministic safety policies (`PolicyEngine`), and strictly whitelisted `sudoers` execution.

By default (`v2.0.0`), the agent monitors **`systemd` services** and **disk space/inodes** across Debian/Ubuntu, RHEL/Rocky/Alma/Fedora, openSUSE, and Arch Linux — with **WiFi recovery (`wifi`)** available as an explicit opt-in domain.

---

## Key Features

* **Single-LLM Diagnosis + Deterministic `PolicyEngine`:** Runs a single structured DSPy call (`IncidentDiagnoser`) per sustained anomaly, then delegates action selection, whitelist checks, tier progression, and escalation strictly to deterministic Python (`sysadmin/policy.py`). Cross-domain hallucinations are structurally impossible.
* **Persistent State (`state.json`) & Operator Control:** Atomically persists attempt history, cooldowns, and escalation halts across daemon restarts. Halted targets stay halted past 30 minutes (sending exponential-backoff reminders without re-executing failed actions) until the target recovers or an operator runs `sysadmin ack <domain>:<target>`.
* **Shadow Mode (`--shadow`) & Audit Reports (`sysadmin report`):** Run safely on production servers collecting real telemetry and logging `"would have executed <action>"` (`mode="shadow"`) with **zero `sudo` invocations**, then summarize accuracy and activity with `sysadmin report --days 7`.
* **Preflight Self-Diagnostics (`sysadmin doctor`):** Read-only host check verifying the service user & `systemd-journal` group, `journalctl -k` access, `.env` `0600` permissions, `sudo -n -l` alignment, Ollama/LLM endpoint reachability, detected package manager, and SELinux `bin_t` labels — printing copy-paste fix commands for every `[FAIL]` or `[WARN]`.
* **LLM-Unavailable Resilience:** Detects consecutive LLM outages (Ollama down, OOM-killed, API timeout/auth failure) and emits rate-limited `llm_unavailable` webhook alerts, with an opt-in `--deterministic-fallback` flag for unambiguous high-severity crashes.
* **Pre-Action Forensic Snapshots:** Before live remediation, captures a fast, bounded, `ENOSPC`-safe read-only snapshot under `artifacts/forensics/<incident_id>.json` (`0600`, retention-capped at 50 files) linked by `incident_id` in `audit.jsonl`.
* **Config-Drift Gate:** Tracks SHA-256 checksums and mtimes of watched service config paths (e.g., `/etc/nginx`, `/etc/postgresql`). If a watched config file changed within the recent window (default 15 minutes) before a service failure, `PolicyEngine` deterministically blocks auto-restart and escalates immediately as a likely config/deployment regression.
* **Cross-Domain Event Correlation:** Aggregates simultaneous or near-simultaneous incidents over a short configurable window (default `12s`) and enforces causal domain priority (`disk` remediation before `systemd` restarts), holding downstream service restarts while an upstream root-cause domain remains active or halted and linking related events via `correlation_id`.
* **Human-in-the-Loop ChatOps Escalation:** Zero-port outbound Telegram & Slack interactive escalation alerts displaying diagnosis, sanitized forensic snapshot excerpt, and action buttons (**Approve & Execute**, **Snooze 1h**, **Resolved Manually + Reason**), plus `sysadmin resolve` CLI — feeding verified human resolution labels directly back into `audit_dataset.py` as clean ground truth for DSPy optimization.
* **Production Packaging, Ansible Role & Prometheus Textfile Metrics:** Ships a multi-host Ansible role (`deploy/ansible/`) handling `sysadmin-agent`, `0600` `.env`, `visudo`-validated `sudoers`, SELinux `bin_t`, and `systemd`, native `.deb`/`.rpm` packaging (`deploy/packaging/`), and zero-port Prometheus `.prom` textfile export (`sysadmin metrics` / `--metrics-path`).
* **Prompt-Injection Hardening:** Strips ANSI/control characters from collected logs and wraps `recent_logs` inside explicit untrusted-data boundaries (`<<<BEGIN_UNTRUSTED_SYSTEM_LOGS ...>>>`).
* **Multi-Distro Least-Privilege `sudoers`:** `sysadmin generate-sudoers` resolves absolute binary paths and detects `apt`, `dnf`, `yum`, `zypper`, or `pacman` automatically.
* **Bounded Rotating Audit Trail & DSPy Optimization:** Writes `0600` UTC JSONL (`10 MiB × 5` rotation) correlated by `incident_id`, and supports leak-free 3-way split optimization (`BootstrapFewShot`, `SIMBA`, `dspy.GEPA`).

---

## Architecture

```mermaid
flowchart TD
    A[Domain Plugins: systemd, disk, opt-in wifi] --> B{Consecutive anomalies >= max_failures?}
    B -- No --> A
    B -- Yes --> C{Cooldown or Persistent Halt in state.json?}
    C -- Yes --> A
    C -- No --> D[Lazy Context Collection + Log Sanitization]
    D --> E[IncidentDiagnoser: Single DSPy LLM Call]
    E -- LLM Down --> F[Rate-limited llm_unavailable Alert + Optional Fallback]
    E --> G[Deterministic PolicyEngine: Tier & Whitelist Gate]
    G -- Shadow Mode --> H[Log shadow_action: would have executed - zero sudo]
    G -- Escalate --> I[Webhook / Desktop Alert + Persistent Halt]
    G -- Remediate --> J[ForensicCollector: pre-action snapshot]
    J --> K[SecureExecutor: whitelisted sudo -n]
    K --> L[Closed-Loop Plugin Verification + AuditLogger]
    L --> M[audit_dataset.py -> sysadmin optimize]
```

---

## Requirements

* **Python:** `>=3.10,<3.15` (CI-tested on Python 3.10–3.14, Ubuntu 24.04 & Rocky Linux 9)
* **Core Dependencies:** `dspy>=3.5.0`, `pydantic>=2.0.0`
* **LLM Provider (choose one):**
  * Local **Ollama** (`ollama_chat/qwen3:1.7b`) — recommended for production Linux hosts (zero external network dependency).
  * **Google AI Studio** (`gemini/gemini-2.5-flash`, `gemini/gemma-4-31b-it`).
  * **OpenRouter** (`openrouter/liquid/lfm-3-1.7b:free`, etc.).

---

## Quick Start (Development & Simulation)

1. **Create a virtual environment and install (PEP 621):**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -e ".[dev]"
   ```

2. **Run linter and offline test suite (no API keys or `sudo` required):**
   ```bash
   ruff check .
   pytest -v
   ```

3. **Run in Shadow Mode or Simulated Dry-Run:**
   ```bash
   # Shadow mode on a real host (zero sudo calls)
   sysadmin daemon --shadow --domains systemd,disk --audit-path ./artifacts/audit.jsonl

   # Cross-platform simulated dry-run
   sysadmin daemon --simulate --dry-run --domains systemd,disk --interval 1 --max-cycles 6 --audit-path ./test_audit.jsonl
   sysadmin report --audit-path ./test_audit.jsonl --days 7
   sysadmin status --audit-path ./test_audit.jsonl
   ```

---

## Linux Production Deployment

### 1. Create the Dedicated Service User

```bash
sudo useradd --system --home-dir /opt/dspy-system-admin --shell /usr/sbin/nologin sysadmin-agent
sudo usermod -aG systemd-journal sysadmin-agent
```

### 2. Install Application & Configure `.env`

```bash
sudo mkdir -p /opt/dspy-system-admin/artifacts
sudo cp -r . /opt/dspy-system-admin/
sudo chown -R sysadmin-agent:sysadmin-agent /opt/dspy-system-admin

sudo -u sysadmin-agent python3 -m venv /opt/dspy-system-admin/.venv
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/pip install -e /opt/dspy-system-admin

sudo cp /opt/dspy-system-admin/.env.example /opt/dspy-system-admin/.env
sudo chown sysadmin-agent:sysadmin-agent /opt/dspy-system-admin/.env
sudo chmod 600 /opt/dspy-system-admin/.env
```

### 3. Generate & Validate Least-Privilege `sudoers`

```bash
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/sysadmin generate-sudoers \
  --user sysadmin-agent \
  --domains systemd,disk \
  --allowed-services nginx.service,postgresql.service,docker.service \
  --output /opt/dspy-system-admin/deploy/sysadmin.sudoers

sudo visudo -cf /opt/dspy-system-admin/deploy/sysadmin.sudoers
sudo install -m 440 /opt/dspy-system-admin/deploy/sysadmin.sudoers /etc/sudoers.d/sysadmin
```

*(Add `--domains systemd,disk,wifi` if deploying on a WiFi-managed Linux host.)*

> **RHEL / Rocky / Alma / Fedora (SELinux Enforcing):**
> ```bash
> sudo semanage fcontext -a -t bin_t "/opt/dspy-system-admin/.venv/bin(/.*)?"
> sudo restorecon -Rv /opt/dspy-system-admin/.venv/bin
> ```

### 4. Run Preflight Diagnostics (`sysadmin doctor`) & Shadow Validation

```bash
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/sysadmin doctor --env-file /opt/dspy-system-admin/.env
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/sysadmin daemon --shadow --env-file /opt/dspy-system-admin/.env --audit-path /opt/dspy-system-admin/artifacts/audit.jsonl
```

After validating decisions with `sysadmin report --mode shadow --days 7`, enable the `systemd` unit (`deploy/sysadmin.service`).

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `sysadmin daemon [options]` | Run the monitor daemon (default `--domains systemd,disk`; supports `--shadow`, `--dry-run`, `--simulate`, `--state-path`, `--forensics-dir`, `--deterministic-fallback`). |
| `sysadmin status [--json]` | Show active plugins, cooldowns, active escalation halts, and recent incidents. |
| `sysadmin ack <domain>:<target>\|all` | Acknowledge and clear an active escalation halt in `state.json`. |
| `sysadmin resolve <ref> --reason "..."` | Record a verified human manual resolution label (feeds `audit_dataset.py` for DSPy optimization) and clear any active halt. |
| `sysadmin report [--days 7] [--mode shadow]` | Summarize diagnoses, shadow would-have-executed actions, verifications, MTTR, LLM latency (`p95`), and escalations. |
| `sysadmin incidents [--domain ...] [--json]` | Read-only constrained query over correlated `audit.jsonl` incident timelines and optional forensic snapshots (`--with-forensics`). |
| `sysadmin metrics [--output <file.prom>]` | Export zero-port Prometheus `node_exporter` textfile collector metrics from `audit.jsonl` and `state.json`. |
| `sysadmin doctor [--user ...] [--json]` | Run read-only host preflight diagnostics (`[OK]/[WARN]/[FAIL]` with exact fix commands). |
| `sysadmin generate-sudoers [options]` | Generate distro-aware least-privilege `sudoers` rules with absolute binary paths. |
| `sysadmin action <name> [--target ...]` | Manually execute a whitelisted action. |
| `sysadmin list-actions` | List all whitelisted actions, tiers, domains, and targets. |
| `sysadmin optimize [options]` | Optimize `IncidentDiagnoser` (`bootstrap`, `simba`, or `gepa`) with leak-free 3-way splits, regression guard, and optional dated `--report-md` summary. |
| `sysadmin export-dataset` | Export correlated `decision` + `verification` incidents from `audit.jsonl` (excludes simulated/dry-run/shadow by default). |
| `sysadmin export-traces` | *[Experimental]* Export verified ChatML teacher traces for offline SFT. |
| `sysadmin watchdog [options]` | Lightweight ping-only WiFi fallback watchdog (no LLM required). |

---

## Project Structure

```text
.
├── .github/workflows/ci.yml   # Python 3.10–3.14 lint/pytest + Ubuntu & Rocky Linux container CI
├── sysadmin/
│   ├── agent.py               # Unified IncidentDiagnoser + LM configuration
│   ├── policy.py              # Deterministic PolicyEngine (action selection & safety invariants)
│   ├── orchestrator.py        # Multi-domain closed-loop orchestrator (shadow, forensics, LLM alerts)
│   ├── state.py               # Atomic persistent state store (state.json) & ack handling
│   ├── escalation.py          # Tiered remediation tracker, persistent halts & webhook alerts
│   ├── forensics.py           # Bounded, ENOSPC-safe pre-action forensic snapshots
│   ├── config_drift.py        # Deterministic Config-Drift Gate (mtime + SHA-256 checksum tracking)
│   ├── correlation.py         # Cross-domain event correlation, aggregation window & causal priority
│   ├── chatops.py             # Two-way Telegram/Slack HITL escalation alerts & operator approval manager
│   ├── metrics.py             # Zero-port Prometheus textfile collector exporter (`.prom` for `node_exporter`)
│   ├── doctor.py              # Read-only preflight host diagnostics (`sysadmin doctor`)
│   ├── report.py              # Audit & shadow-mode accuracy/MTTR/p95 report generator (`sysadmin report`)
│   ├── incidents.py           # Read-only constrained incident query engine (`sysadmin incidents`)
│   ├── audit.py               # 0600 rotating JSONL audit logger with incident_id correlation
│   ├── audit_dataset.py       # Multi-domain audit -> DSPy dataset extractor
│   ├── config.py              # Post-CLI typed AppConfig (CLI > OS env > --env-file > defaults)
│   ├── constants.py           # Whitelisted actions, tiers, and thresholds
│   ├── distro.py              # Multi-distro package manager detection & sudoers generator
│   ├── executor.py            # Least-privilege whitelisted `sudo -n` command executor
│   ├── log_collector.py       # journalctl collector + untrusted log sanitization/boundaries
│   ├── monitor.py             # WiFi operstate + iw monitor + simulator
│   ├── verifier.py            # Closed-loop WiFi verifier + gateway auto-detection
│   ├── dataset.py             # Multi-domain eval fixtures & 3-way split builders
│   ├── optimize.py            # DSPy optimization (BootstrapFewShot, SIMBA, GEPA)
│   ├── signatures.py          # Strict Pydantic v2 & prompt-injection-hardened DSPy signatures
│   ├── cli.py                 # Unified CLI entrypoint (`sysadmin`)
│   └── plugins/               # Modular domain plugins (base, systemd, disk, wifi)
├── deploy/
│   ├── ansible/               # Multi-host Ansible role (`sysadmin_agent`) + example playbook
│   ├── packaging/             # Native `.deb` & `.rpm` packaging specs + build script
│   ├── sysadmin.service
│   └── sysadmin.sudoers
├── tests/                     # Comprehensive offline pytest suite
├── pyproject.toml             # PEP 621 project metadata (v2.0.0)
└── README.md
```

---

## License

MIT
