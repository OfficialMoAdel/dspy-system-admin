Name:           dspy-system-admin
Version:        2.0.0
Release:        1%{?dist}
Summary:        DSPy-based least-privilege self-healing Linux administration agent

License:        MIT
URL:            https://github.com/OfficialMoAdel/dspy-system-admin
Source0:        %{name}-%{version}.tar.gz
BuildArch:      noarch

%if 0%{?rhel} == 9
Requires:       python3.11
Requires:       python3.11-pip
%else
Requires:       python3 >= 3.10
Requires:       python3-pip
%endif
Requires:       sudo
Requires:       systemd
Recommends:     policycoreutils-python-utils

%description
A server-first, zero-port, least-privilege Linux administration daemon built
with DSPy, Pydantic v2, deterministic PolicyEngine safety gates, pre-action
forensic snapshots, Config-Drift Gate, Cross-Domain Event Correlation,
two-way ChatOps escalation, and Prometheus textfile collector metrics.

%prep
%autosetup -n %{name}-%{version}

%build
# Pure Python application; isolated virtualenv is created in %post.

%install
rm -rf %{buildroot}
install -d -m 0755 %{buildroot}/opt/dspy-system-admin
install -d -m 0750 %{buildroot}/opt/dspy-system-admin/artifacts
install -d -m 0750 %{buildroot}/opt/dspy-system-admin/artifacts/forensics
install -d -m 0755 %{buildroot}%{_unitdir}

cp -a pyproject.toml README.md .env.example sysadmin %{buildroot}/opt/dspy-system-admin/
install -m 0644 deploy/sysadmin.service %{buildroot}%{_unitdir}/sysadmin.service

%pre
getent group sysadmin-agent >/dev/null || groupadd --system sysadmin-agent
getent passwd sysadmin-agent >/dev/null || \
    useradd --system --gid sysadmin-agent --home-dir /opt/dspy-system-admin \
    --shell /usr/sbin/nologin sysadmin-agent
if getent group systemd-journal >/dev/null; then
    usermod -aG systemd-journal sysadmin-agent || :
fi

%post
APP_DIR="/opt/dspy-system-admin"
VENV_DIR="${APP_DIR}/.venv"

chown -R sysadmin-agent:sysadmin-agent "${APP_DIR}"
chmod 0750 "${APP_DIR}/artifacts" "${APP_DIR}/artifacts/forensics"

if [ ! -f "${APP_DIR}/.env" ] && [ -f "${APP_DIR}/.env.example" ]; then
    cp "${APP_DIR}/.env.example" "${APP_DIR}/.env"
    chown sysadmin-agent:sysadmin-agent "${APP_DIR}/.env"
    chmod 0600 "${APP_DIR}/.env"
fi

%if 0%{?rhel} == 9
PYTHON_BIN="python3.11"
%else
PYTHON_BIN="python3"
%endif

if [ ! -x "${VENV_DIR}/bin/python" ]; then
    su -s /bin/sh sysadmin-agent -c "${PYTHON_BIN} -m venv '${VENV_DIR}'"
fi
su -s /bin/sh sysadmin-agent -c "'${VENV_DIR}/bin/pip' install --no-cache-dir -e '${APP_DIR}'"

if [ ! -f /etc/sudoers.d/sysadmin ]; then
    TMP_SUDOERS="$(mktemp /tmp/sysadmin.sudoers.XXXXXX)"
    trap 'rm -f "${TMP_SUDOERS}"' EXIT
    "${VENV_DIR}/bin/sysadmin" generate-sudoers \
        --user sysadmin-agent \
        --domains systemd,disk \
        --allowed-services nginx.service,postgresql.service,docker.service \
        --output "${TMP_SUDOERS}"
    visudo -cf "${TMP_SUDOERS}"
    install -m 0440 -o root -g root "${TMP_SUDOERS}" /etc/sudoers.d/sysadmin
    rm -f "${TMP_SUDOERS}"
    trap - EXIT
fi

if command -v getenforce >/dev/null 2>&1 && [ "$(getenforce)" != "Disabled" ]; then
    if command -v semanage >/dev/null 2>&1; then
        semanage fcontext -a -t bin_t "${VENV_DIR}/bin(/.*)?" 2>/dev/null || true
    fi
    if command -v restorecon >/dev/null 2>&1; then
        restorecon -Rv "${VENV_DIR}/bin" >/dev/null 2>&1 || true
    fi
fi

%systemd_post sysadmin.service

%preun
%systemd_preun sysadmin.service

%postun
%systemd_postun_with_restart sysadmin.service

%files
%license README.md
%dir %attr(0755, sysadmin-agent, sysadmin-agent) /opt/dspy-system-admin
%dir %attr(0750, sysadmin-agent, sysadmin-agent) /opt/dspy-system-admin/artifacts
%dir %attr(0750, sysadmin-agent, sysadmin-agent) /opt/dspy-system-admin/artifacts/forensics
/opt/dspy-system-admin/pyproject.toml
/opt/dspy-system-admin/README.md
/opt/dspy-system-admin/.env.example
/opt/dspy-system-admin/sysadmin
%{_unitdir}/sysadmin.service

%changelog
* Wed Dec 23 2026 OfficialMoAdel <noreply@github.com> - 2.0.0-1
- Initial v2.0.0 server-first RPM package with least-privilege sudoers, SELinux bin_t labeling, and systemd unit.
