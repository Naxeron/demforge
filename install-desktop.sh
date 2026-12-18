#!/bin/sh
set -eu

REPO_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
APP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/scalable/apps"
MIME_DIR="${HOME}/.local/share/mime/packages"

echo "Building release binaries (demforge + demforge-view)..."
(cd "${REPO_DIR}" && cargo build --release --features viewer --bin demforge --bin demforge-view)

mkdir -p "${BIN_DIR}" "${APP_DIR}" "${ICON_DIR}" "${MIME_DIR}"

install -m 755 "${REPO_DIR}/target/release/demforge" "${BIN_DIR}/demforge"
install -m 755 "${REPO_DIR}/target/release/demforge-view" "${BIN_DIR}/demforge-view"
install -m 644 "${REPO_DIR}/assets/demforge.svg" "${ICON_DIR}/demforge.svg"
install -m 644 "${REPO_DIR}/assets/demforge-tf2-demo.xml" "${MIME_DIR}/demforge-tf2-demo.xml"

if [ -x "${BIN_DIR}/normal-prio" ]; then
    EXEC_LINE="${BIN_DIR}/normal-prio ${BIN_DIR}/demforge-view"
else
    EXEC_LINE="${BIN_DIR}/demforge-view"
fi

sed "s|__EXEC_PATH__|${EXEC_LINE}|g" "${REPO_DIR}/assets/demforge.desktop" > "${APP_DIR}/demforge.desktop"
chmod 644 "${APP_DIR}/demforge.desktop"

if command -v update-mime-database >/dev/null 2>&1; then
    update-mime-database "${HOME}/.local/share/mime"
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${APP_DIR}"
fi
if command -v xdg-mime >/dev/null 2>&1; then
    xdg-mime default demforge.desktop application/x-tf2-demo
fi

echo "Installed DemForge Studio:"
echo "  Binary:   ${BIN_DIR}/demforge-view"
echo "  CLI:      ${BIN_DIR}/demforge"
echo "  Launcher: ${APP_DIR}/demforge.desktop"
echo "  MIME:     *.dem -> application/x-tf2-demo -> demforge.desktop"
