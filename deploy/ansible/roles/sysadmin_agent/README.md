# Ansible Role: `sysadmin_agent`

Deploys `dspy-system-admin` across Debian/Ubuntu and RHEL/Rocky/Alma/Fedora fleets while preserving the zero-port, local least-privilege execution model:

* Creates the dedicated `sysadmin-agent` system user (`systemd-journal` group, `/usr/sbin/nologin`).
* Installs `dspy-system-admin` inside an isolated virtualenv (`/opt/dspy-system-admin/.venv`).
* Renders a locked-down `0600` `.env` file (`no_log: true`).
* Generates distro-aware least-privilege `sudoers` rules via `sysadmin generate-sudoers` and validates them with `visudo -cf` before installing `/etc/sudoers.d/sysadmin` (`0440`).
* Applies SELinux `bin_t` contexts (`semanage fcontext` + `restorecon`) automatically on enforcing hosts.
* Installs and starts `sysadmin.service` (defaulting to `--shadow` mode until validated).
* Optionally configures zero-port Prometheus `node_exporter` textfile metrics (`sysadmin_agent_prometheus_enabled: true`).

## Quick Usage

```bash
ansible-playbook -i inventory.ini deploy/ansible/playbook.yml \
  -e "sysadmin_agent_shadow_mode=true" \
  -e "sysadmin_agent_prometheus_enabled=true"
```
