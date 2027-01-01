#!/usr/bin/env bash
# Build native .deb and/or .rpm packages for dspy-system-admin from the repository root.
# Usage:
#   ./deploy/packaging/build-packages.sh deb
#   ./deploy/packaging/build-packages.sh rpm
#   ./deploy/packaging/build-packages.sh all
set -euo pipefail

TARGET="${1:-all}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DIST_DIR="${REPO_ROOT}/dist/packages"
PKG_NAME="dspy-system-admin"
VERSION="$(python3 -c 'import pathlib, sys, tomllib; print(tomllib.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))["project"]["version"])' "${REPO_ROOT}/pyproject.toml" 2>/dev/null || grep -m1 '^version' "${REPO_ROOT}/pyproject.toml" | cut -d'"' -f2)"

mkdir -p "${DIST_DIR}"

build_deb() {
    command -v dpkg-deb >/dev/null 2>&1 || { echo "Error: dpkg-deb not found" >&2; exit 1; }
    local work
    work="$(mktemp -d)"
    trap 'rm -rf "${work}"' RETURN

    local root="${work}/${PKG_NAME}_${VERSION}_all"
    mkdir -p "${root}/DEBIAN" "${root}/opt/dspy-system-admin" "${root}/lib/systemd/system"

    sed "s/^Version: .*/Version: ${VERSION}/" "${REPO_ROOT}/deploy/packaging/deb/control" > "${root}/DEBIAN/control"
    install -m 0755 "${REPO_ROOT}/deploy/packaging/deb/postinst" "${root}/DEBIAN/postinst"
    install -m 0755 "${REPO_ROOT}/deploy/packaging/deb/prerm" "${root}/DEBIAN/prerm"
    install -m 0755 "${REPO_ROOT}/deploy/packaging/deb/postrm" "${root}/DEBIAN/postrm"

    cp -a "${REPO_ROOT}/pyproject.toml" "${REPO_ROOT}/README.md" "${REPO_ROOT}/.env.example" "${REPO_ROOT}/sysadmin" \
        "${root}/opt/dspy-system-admin/"
    find "${root}/opt/dspy-system-admin" -name "__pycache__" -type d -exec rm -rf {} +
    install -m 0644 "${REPO_ROOT}/deploy/sysadmin.service" "${root}/lib/systemd/system/sysadmin.service"

    local out="${DIST_DIR}/${PKG_NAME}_${VERSION}_all.deb"
    dpkg-deb --build --root-owner-group "${root}" "${out}"
    echo "Built Debian package: ${out}"
}

build_rpm() {
    command -v rpmbuild >/dev/null 2>&1 || { echo "Error: rpmbuild not found" >&2; exit 1; }
    local topdir
    topdir="$(mktemp -d)"
    trap 'rm -rf "${topdir}"' RETURN
    mkdir -p "${topdir}"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}

    local stage="${topdir}/${PKG_NAME}-${VERSION}"
    mkdir -p "${stage}/deploy"
    cp -a "${REPO_ROOT}/pyproject.toml" "${REPO_ROOT}/README.md" "${REPO_ROOT}/.env.example" "${REPO_ROOT}/sysadmin" "${stage}/"
    cp -a "${REPO_ROOT}/deploy/sysadmin.service" "${stage}/deploy/"
    find "${stage}" -name "__pycache__" -type d -exec rm -rf {} +

    tar -C "${topdir}" -czf "${topdir}/SOURCES/${PKG_NAME}-${VERSION}.tar.gz" "${PKG_NAME}-${VERSION}"
    sed "s/^Version:.*/Version:        ${VERSION}/" "${REPO_ROOT}/deploy/packaging/rpm/dspy-system-admin.spec" \
        > "${topdir}/SPECS/${PKG_NAME}.spec"

    rpmbuild --define "_topdir ${topdir}" -bb "${topdir}/SPECS/${PKG_NAME}.spec"
    cp -a "${topdir}/RPMS/noarch/"*.rpm "${DIST_DIR}/"
    echo "Built RPM package(s) in: ${DIST_DIR}"
}

case "${TARGET}" in
    deb) build_deb ;;
    rpm) build_rpm ;;
    all) build_deb; build_rpm ;;
    *) echo "Usage: $0 [deb|rpm|all]" >&2; exit 2 ;;
esac
