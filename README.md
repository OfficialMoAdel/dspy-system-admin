# DSPy System Admin Agent (`dspy-system-admin`)

A self-healing Linux WiFi system administration agent built with **DSPy 3.5**, **Pydantic v2**, and least-privilege `sudoers` execution. Originally designed to detect and recover from MediaTek **MT7925** WiFi driver issues (`wlP9s9`), it combines a lightweight deterministic gatekeeper with log-aware LLM diagnosis, tiered remediation, closed-loop verification, and automated DSPy optimization.

---

## Key Features

* **Deterministic Gatekeeper:** Polls link metrics via `/sys/class/net/<iface>/operstate` and `iw` with consecutive-failure gating (`--max-failures`) so transient glitches never trigger LLM calls or interface resets.
* **Log-Aware Diagnosis:** On sustained anomalies, collects bounded, filtered context from `journalctl -u NetworkManager` and `dmesg` to distinguish driver RX stalls (`wifi_rx_degraded`), `auth_or_dhcp_error`, `firmware_hang`, and `interface_down`.
* **Strict Least-Privilege Security:** Runs as an unprivileged `systemd --user` service. All commands are strictly validated against an explicit whitelist (`ALLOWED_ACTIONS`) and executed via `sudo -n` with `shlex.split` (no `shell=True`).
* **Tiered Remediation & Escalation:** Progresses safely from least intrusive to most intrusive:
  1. **Tier 1 (`wifi_reset` / `wifi_up`):** `ip link set <iface> down/up`
  2. **Tier 2 (`nmcli_reconnect`):** `nmcli device disconnect/connect <iface>`
  3. **Tier 3 (`driver_reload`):** `modprobe -r mt7925e && modprobe mt7925e`
  4. **Tier 4 (`escalate`):** Halts automated actions, logs an `escalation` event, and notifies via optional Webhook (`ESCALATION_WEBHOOK_URL`) or `notify-send`.
* **Closed-Loop Verification & Audit Trail:** Verifies recovery after each action (link metrics + gateway `ping`) and writes UTC ISO-8601 JSONL records (`decision`, `intent`, `action`, `verification`, `escalation`, `error`).
* **DSPy Optimization Pipeline:** Supports `BootstrapFewShot`, `SIMBA`, and reflective prompt evolution via **`dspy.GEPA`** (with predictor-level textual feedback), exports verified real-world incidents from `audit.jsonl`, includes retry with backoff during evaluation, and enforces a **Regression Guard**.
* **Colab-Ready Teacher Traces Export:** `sysadmin export-traces` runs a strong cloud teacher LM, filters strictly with `agent_metric`, and exports ChatML JSONL (`messages`) ready for future local LoRA/Unsloth/TRL fine-tuning on Google Colab.
* **Cross-Platform Simulation (Windows/macOS):** Includes `SimulatedNetworkMonitor`, `SimulatedLogCollector`, and `SimulatedNetworkVerifier` so the entire pipeline and `pytest` suite can be tested without Linux WiFi hardware.

---

## Architecture

```mermaid
flowchart TD
    A[NetworkMonitor: operstate + iw] --> B{Consecutive anomalies >= max_failures?}
    B -- No --> A
    B -- Yes --> C{Cooldown or Escalation Halt?}
    C -- Yes --> A
    C -- No --> D[LogCollector: journalctl + dmesg]
    D --> E[SysAdminAgent: DSPy Diagnoser + Tiered Decider]
    E --> F[AuditLogger: decision JSONL]
    F --> G{action != none & confidence > 0.7?}
    G -- No --> A
    G -- Yes --> H[RemediationTracker: enforce tier progression]
    H -- Escalate --> I[Send Alert + Escalation Halt]
    H -- Execute --> J[SecureExecutor: whitelisted sudo -n]
    J --> K[Wait post_reset_sleep]
    K --> L[NetworkVerifier: fresh metrics + gateway ping]
    L --> M[AuditLogger: verification JSONL]
    M --> N[audit_dataset.py -> sysadmin optimize]
```

---

## Requirements

* **Python:** `>=3.10,<3.15` (tested on Python 3.14)
* **Core Dependencies:** `dspy>=3.5.0`, `pydantic>=2.0.0`
* **LLM Provider (choose one):**
  * Local **Ollama** (`ollama_chat/qwen3:1.7b`) — recommended for real Linux deployments so the agent still works when WiFi is down.
  * **Google AI Studio** (`gemini/gemma-4-31b-it`, `gemini/gemma-4-26b-a4b-it`, `gemini/gemini-3.5-flash-lite`) — great for development and optimization.
  * **OpenRouter** (`openrouter/liquid/lfm-3-1.7b:free`, etc.).

---

## Quick Start (Windows / Development Simulation)

1. **Create and activate a virtual environment:**
   ```powershell
   py -3.14 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -e . pytest
   ```

2. **Configure `.env`:**
   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```
   Set your provider model and key, for example:
   ```env
   LLM_MODEL=gemini/gemma-4-31b-it
   GEMINI_API_KEY=your-api-key-here
   LLM_TEMPERATURE=0.0
   LLM_MAX_TOKENS=4096
   ```

3. **Run the offline test suite (no API calls or `sudo` required):**
   ```powershell
   pytest -v
   ```

4. **Run a full closed-loop simulation in dry-run mode:**
   ```powershell
   sysadmin daemon --simulate --dry-run --interval 1 --post-reset-sleep 1 --cooldown 30 --max-cycles 8 --audit-path .	est_audit.jsonl
   Get-Content .	est_audit.jsonl
   ```

5. **Export verified incidents & optimize the DSPy agent:**
   ```powershell
   sysadmin export-dataset --audit-path .	est_audit.jsonl --output .\artifacts\audit_dataset.jsonl
   sysadmin optimize --target agent --optimizer bootstrap --train-n 1 --val-n 1 --max-demos 4 --audit-dataset .	est_audit.jsonl --request-delay 2 --eval-retries 2 --output .\artifacts\compiled_agent.json
   ```

6. **Run with the compiled DSPy artifact:**
   ```powershell
   sysadmin daemon --simulate --dry-run --compiled-model .\artifacts\compiled_agent.json --interval 1 --max-cycles 8
   ```

---


### Advanced: Reflective Optimization (`dspy.GEPA`) & Colab Teacher Traces

1. **Reflective prompt evolution with `dspy.GEPA` (requires `pip install gepa` on Python `<3.15`):**
   ```powershell
   pip install gepa
   sysadmin optimize --target agent --optimizer gepa --model gemini/gemini-3.5-flash-lite --reflection-model gemini/gemma-4-31b-it --gepa-max-calls 20 --num-threads 1 --output .\artifacts\compiled_agent_gepa.json
   ```

2. **Export strictly verified Teacher Traces for future Google Colab LoRA/SFT fine-tuning:**
   ```powershell
   sysadmin export-traces --model gemini/gemma-4-31b-it --train-n 2 --audit-dataset .\test_audit.jsonl --output .\artifacts\teacher_traces.jsonl
   ```
   *(Pass `--strip-metadata` if you want strict `{"messages": [...]}` lines without metadata fields).*

---

## Linux Production Deployment

> **Important:** For real WiFi recovery on Linux, use a **local Ollama model** (e.g., `ollama_chat/qwen3:1.7b`) so diagnosis remains available even when the internet connection drops.

Run the agent under a dedicated non-login system user (`sysadmin-agent`) with least-privilege `sudoers` rules.

### 1. Create the Dedicated Service User

```bash
sudo useradd --system --home-dir /opt/dspy-system-admin --shell /usr/sbin/nologin sysadmin-agent
# Grant read-only systemd journal access without sudo
sudo usermod -aG systemd-journal sysadmin-agent
```

### 2. Install the Application and Virtual Environment

```bash
sudo mkdir -p /opt/dspy-system-admin/artifacts
sudo cp -r . /opt/dspy-system-admin/
sudo chown -R sysadmin-agent:sysadmin-agent /opt/dspy-system-admin

sudo -u sysadmin-agent python3 -m venv /opt/dspy-system-admin/.venv
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/pip install -e /opt/dspy-system-admin

# Pull local Ollama model (recommended for offline WiFi recovery)
ollama pull qwen3:1.7b
```

Configure `/opt/dspy-system-admin/.env` from `.env.example` and lock file permissions:

```bash
sudo cp /opt/dspy-system-admin/.env.example /opt/dspy-system-admin/.env
sudo chown sysadmin-agent:sysadmin-agent /opt/dspy-system-admin/.env
sudo chmod 600 /opt/dspy-system-admin/.env
```

Example `.env` for Linux production:

```env
LLM_MODEL=ollama_chat/qwen3:1.7b
OLLAMA_HOST=http://localhost:11434
# Optional: enable only after generating a fresh compiled artifact with `sysadmin optimize`
# SYSADMIN_COMPILED_AGENT=artifacts/compiled_agent.json

DEFAULT_GATEWAY=192.168.8.1
SYSADMIN_ALLOWED_SERVICES=nginx.service,postgresql.service,docker.service
SYSADMIN_IGNORED_SERVICES=
SYSADMIN_DISK_MOUNTS=/
SYSADMIN_DISK_SPACE_THRESHOLD=85
SYSADMIN_DISK_INODE_THRESHOLD=85
```

### 3. Generate, Validate, and Install Least-Privilege `sudoers` (Multi-Distro)

Use `sysadmin generate-sudoers` to automatically detect absolute binary paths and the host package manager (`apt`, `dnf`, `yum`, `zypper`, or `pacman`) and keep `SYSADMIN_SYSTEMD` aligned with your allowed services:

```bash
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/sysadmin generate-sudoers   --user sysadmin-agent   --domains wifi,systemd,disk   --allowed-services nginx.service,postgresql.service,docker.service   --output /opt/dspy-system-admin/deploy/sysadmin.sudoers

sudo visudo -cf /opt/dspy-system-admin/deploy/sysadmin.sudoers
sudo install -m 440 /opt/dspy-system-admin/deploy/sysadmin.sudoers /etc/sudoers.d/sysadmin

# Confirm only explicitly whitelisted commands are allowed
sudo -u sysadmin-agent sudo -l
```

> **RHEL / CentOS Stream / Rocky / AlmaLinux / Fedora (SELinux):** If SELinux is in `Enforcing` mode, label the virtualenv binaries so `systemd` can execute them from `/opt`:
> ```bash
> sudo semanage fcontext -a -t bin_t "/opt/dspy-system-admin/.venv/bin(/.*)?"
> sudo restorecon -Rv /opt/dspy-system-admin/.venv/bin
> ```

### 4. Smoke-Test in Dry-Run Mode

```bash
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/sysadmin list-actions
sudo -u sysadmin-agent /opt/dspy-system-admin/.venv/bin/sysadmin daemon   --domains wifi,systemd,disk   --dry-run   --max-cycles 2   --env-file /opt/dspy-system-admin/.env   --audit-path /opt/dspy-system-admin/artifacts/audit.jsonl
```

### 5. Run as a `systemd` Service

Create `/etc/systemd/system/sysadmin-agent.service`:

```ini
[Unit]
Description=DSPy Multi-Domain System Admin Agent
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=sysadmin-agent
Group=sysadmin-agent
WorkingDirectory=/opt/dspy-system-admin
ExecStart=/opt/dspy-system-admin/.venv/bin/sysadmin daemon   --domains wifi,systemd,disk   --env-file /opt/dspy-system-admin/.env   --audit-path /opt/dspy-system-admin/artifacts/audit.jsonl
Restart=on-failure
RestartSec=10
# Do NOT set NoNewPrivileges=yes, because sudo -n requires privilege elevation for whitelisted commands.
PrivateTmp=yes
ProtectHome=yes

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now sysadmin-agent.service
sudo journalctl -u sysadmin-agent.service -f
```

---

## CLI Reference

| Command | Description |
| :--- | :--- |
| `sysadmin daemon [options]` | Run the self-healing monitor daemon (`--simulate`, `--dry-run`, `--compiled-model`, `--cooldown`, `--max-failures`, `--skip-verify`). |
| `sysadmin action <name>` | Manually execute a whitelisted action (`wifi_reset`, `nmcli_reconnect`, `driver_reload`, `wifi_down`, `wifi_up`). |
| `sysadmin list-actions` | Display all whitelisted actions, their tiers, and permitted interfaces. |
| `sysadmin optimize [options]` | Run DSPy optimization (`--optimizer bootstrap\|simba\|gepa`, `--reflection-model`, `--gepa-budget`, `--gepa-max-calls`, `--audit-dataset`, `--eval-retries`, `--force-save`). |
| `sysadmin export-traces` | Run a strong teacher LM and export strictly verified ChatML JSONL traces for future Google Colab fine-tuning. |
| `sysadmin export-dataset` | Extract correlated `decision` + `verification` incidents from `audit.jsonl` into a JSONL dataset. |
| `sysadmin watchdog [options]` | Run the lightweight ping-only fallback watchdog (no LLM required). |

---

## Project Structure

```text
.
├── sysadmin/
│   ├── agent.py           # DSPy modules (NetworkDiagnoser, ActionDecider, SysAdminAgent) & LM config
│   ├── audit.py           # UTC JSONL audit logger (decision, intent, action, verification, escalation, error)
│   ├── audit_dataset.py   # Correlates audit.jsonl into real DSPy training examples
│   ├── cli.py             # Unified CLI entrypoint (`sysadmin`)
│   ├── constants.py       # Single source of truth for thresholds, tiers, whitelist, and .env loader
│   ├── dataset.py         # Fault-first stratified synthetic dataset generator
│   ├── escalation.py      # Rolling-window tier progression tracker & webhook/desktop alerts
│   ├── executor.py        # Least-privilege whitelisted `sudo -n` command executor
│   ├── log_collector.py   # Filtered `journalctl` / `dmesg` collector + Windows simulator
│   ├── monitor.py         # Linux `operstate` + `iw` monitor + Windows simulator
│   ├── optimize.py        # DSPy optimization, retry-safe evaluation, and regression guard
│   ├── signatures.py      # Strict Pydantic v2 & DSPy Signature schemas
│   ├── teacher_export.py  # Exports strictly verified Teacher Traces to ChatML JSONL for Colab SFT
│   ├── verifier.py        # Closed-loop post-remediation verifier (metrics + gateway ping)
│   └── watchdog.py        # Ping-only fallback watchdog
├── deploy/
│   ├── sysadmin.sudoers
│   ├── sysadmin.service
│   ├── wifi-watchdog.service
│   └── wifi-watchdog-fast.service
├── tests/                 # Offline unit test suite (pytest)
├── .env.example
├── pyproject.toml
└── README.md
```

---

## License

MIT
