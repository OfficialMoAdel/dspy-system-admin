"""Tests for multi-distro Linux package manager detection, binary resolution, and sudoers generation."""
from __future__ import annotations

import pytest

from sysadmin.audit import AuditLogger
from sysadmin.distro import (
    detect_package_manager,
    generate_sudoers,
    get_pkg_clean_command,
    parse_os_release,
    resolve_binary,
)
from sysadmin.executor import SecureExecutor
from sysadmin.plugins.disk_plugin import DiskPlugin


class TestDistroDetection:
    def test_parse_os_release_strips_quotes_and_comments(self):
        sample = (
            "# comment\n"
            'NAME="Rocky Linux"\n'
            'ID="rocky"\n'
            'ID_LIKE="rhel centos fedora"\n'
        )
        parsed = parse_os_release(sample)
        assert parsed["ID"] == "rocky"
        assert parsed["ID_LIKE"] == "rhel centos fedora"

    @pytest.mark.parametrize(
        "pm_key,expected_bin,expected_cmd,expected_cache",
        [
            ("apt", "apt-get", "/usr/bin/apt-get clean", "/var/cache/apt/archives"),
            ("dnf", "dnf", "/usr/bin/dnf clean all", "/var/cache/dnf"),
            ("yum", "yum", "/usr/bin/yum clean all", "/var/cache/yum"),
            ("zypper", "zypper", "/usr/bin/zypper clean --all", "/var/cache/zypp"),
            ("pacman", "paccache", "/usr/bin/paccache -rk2", "/var/cache/pacman/pkg"),
        ],
    )
    def test_detect_by_override_and_clean_command(
        self, pm_key, expected_bin, expected_cmd, expected_cache
    ):
        profile = detect_package_manager(override=pm_key)
        assert profile.name == pm_key
        assert profile.binary_name == expected_bin
        assert profile.cache_dir == expected_cache
        assert get_pkg_clean_command(profile=profile, which_fn=lambda _: None) == expected_cmd

    def test_detect_invalid_override_raises(self):
        with pytest.raises(ValueError, match="Unsupported package manager"):
            detect_package_manager(override="apk")

    def test_detect_by_installed_binary_prefers_present_tool(self):
        def fake_which(name: str) -> str | None:
            return "/usr/bin/dnf" if name == "dnf" else None

        profile = detect_package_manager(which_fn=fake_which)
        assert profile.name == "dnf"
        assert get_pkg_clean_command(which_fn=fake_which) == "/usr/bin/dnf clean all"

    def test_detect_from_os_release_when_which_returns_none(self, tmp_path):
        os_rel = tmp_path / "os-release"
        os_rel.write_text('ID=almalinux\nID_LIKE="rhel centos fedora"\n', encoding="utf-8")
        profile = detect_package_manager(os_release_path=os_rel, which_fn=lambda _: None)
        assert profile.name == "dnf"

    def test_resolve_binary_uses_posix_path_when_available(self):
        assert resolve_binary("ip", "/usr/sbin/ip", which_fn=lambda _: "/usr/bin/ip") == "/usr/bin/ip"
        assert resolve_binary("ip", "/usr/sbin/ip", which_fn=lambda _: None) == "/usr/sbin/ip"


class TestSudoersGeneration:
    def test_generate_sudoers_for_rhel_dnf(self):
        fake_paths = {
            "ip": "/usr/sbin/ip",
            "nmcli": "/usr/bin/nmcli",
            "modprobe": "/usr/sbin/modprobe",
            "systemctl": "/usr/bin/systemctl",
            "journalctl": "/usr/bin/journalctl",
            "dnf": "/usr/bin/dnf",
        }
        content = generate_sudoers(
            user="sysadmin-agent",
            iface="wlP9s9",
            allowed_services=["httpd", "postgresql.service"],
            domains=["systemd", "disk"],
            pkg_manager="dnf",
            which_fn=fake_paths.get,
        )
        assert "RHEL / Rocky / Alma / Fedora (dnf)" in content
        assert "/usr/bin/systemctl restart httpd.service" in content
        assert "/usr/bin/systemctl restart postgresql.service" in content
        assert "/usr/bin/systemctl reload" not in content
        assert "/usr/bin/dnf clean all" in content
        assert "SYSADMIN_WIFI_L1" not in content
        assert "sysadmin-agent ALL=(root) NOPASSWD: SYSADMIN_SYSTEMD, SYSADMIN_DISK" in content

    def test_generate_sudoers_for_arch_pacman(self):
        fake_paths = {
            "journalctl": "/usr/bin/journalctl",
            "paccache": "/usr/bin/paccache",
        }
        content = generate_sudoers(
            user="sysadmin-agent",
            domains=["disk"],
            pkg_manager="pacman",
            which_fn=fake_paths.get,
        )
        assert "/usr/bin/paccache -rk2" in content
        assert "sysadmin-agent ALL=(root) NOPASSWD: SYSADMIN_DISK" in content


class TestMultiDistroExecutorAndDiskPlugin:
    def test_executor_pkg_cache_clean_uses_distro_override(self, tmp_path):
        audit = AuditLogger(str(tmp_path / "audit.jsonl"))
        executor = SecureExecutor(audit, dry_run=True, pkg_manager="dnf")
        built = executor._build_cmds_for_target("pkg_cache_clean", "/")
        assert built is not None
        param_key, cmds = built
        assert param_key == "mount"
        assert cmds == [["/usr/bin/sudo", "-n", "/usr/bin/dnf", "clean", "all"]]
        assert executor._build_cmds_for_target("pkg_cache_clean", "/data") is None

    def test_disk_plugin_uses_distro_cache_dir(self):
        plugin = DiskPlugin(pkg_manager="dnf")
        assert plugin.pkg_manager.cache_dir == "/var/cache/dnf"
