# Native Linux Packaging (`.deb` & `.rpm`)

Build distribution packages from the repository root without adding runtime dependencies:

```bash
# Debian / Ubuntu (.deb)
bash deploy/packaging/build-packages.sh deb

# RHEL / Rocky / Alma / Fedora (.rpm)
bash deploy/packaging/build-packages.sh rpm
```

Both packages:
* Create the dedicated `sysadmin-agent` system account in the `systemd-journal` group (`/usr/sbin/nologin`).
* Install into `/opt/dspy-system-admin` with an isolated `.venv` and `0600` `.env` file.
* Generate and validate `/etc/sudoers.d/sysadmin` (`0440`) via `sysadmin generate-sudoers` and `visudo -cf`.
* Install `/lib/systemd/system/sysadmin.service` (or `%{_unitdir}/sysadmin.service` on RPM) and apply SELinux `bin_t` labels on enforcing RHEL-family hosts.
