#!/usr/bin/env bash
# Build and flash a sketch from this folder to the ESP32.
#
#   tools/flash.sh                                   flash stroke-trainer-ui.ino (port auto-detected)
#   tools/flash.sh test-flexsensor-firebase.ino      flash another sketch
#   tools/flash.sh <sketch.ino> /dev/cu.X            flash to that port
#   tools/flash.sh <sketch.ino> build                build only
#   tools/flash.sh <sketch.ino> monitor              flash, then open the serial monitor
#
# PlatformIO cannot build inside this folder while its name ends with a space, so the sketch is
# built from a small PlatformIO project in a temp folder that links back to the files here.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SKETCH="stroke-trainer-ui.ino"
if [[ "${1:-}" == *.ino ]]; then
  SKETCH="$1"
  shift
fi
[ -f "$HERE/$SKETCH" ] || { echo "no sketch $SKETCH in $HERE"; exit 1; }
[ -f "$HERE/credentials.h" ] || { echo "missing credentials.h - copy credentials.example.h and fill it in"; exit 1; }

PIO="$(command -v pio || true)"
[ -z "$PIO" ] && PIO="$HOME/.platformio/penv/bin/pio"
[ -x "$PIO" ] || { echo "PlatformIO not found (install the VS Code extension or pip install platformio)"; exit 1; }

BUILD="${TMPDIR:-/tmp}/esp32-build-${SKETCH%.ino}"
rm -rf "$BUILD/src"
mkdir -p "$BUILD/src"
cp "$HERE/$SKETCH" "$BUILD/src/main.cpp"  # as C++: the .ino preprocessor mangles raw-string web pages
for header in "$HERE"/*.h; do
  ln -sfn "$header" "$BUILD/src/$(basename "$header")"
done
cat > "$BUILD/platformio.ini" <<'EOF'
[env:esp32]
platform = espressif32
board = esp32dev
framework = arduino
monitor_speed = 115200
upload_speed = 921600
monitor_filters = esp32_exception_decoder
EOF

case "${1:-}" in
  build) "$PIO" run -d "$BUILD" ;;
  monitor) "$PIO" run -d "$BUILD" -t upload && "$PIO" device monitor -d "$BUILD" ;;
  *) "$PIO" run -d "$BUILD" -t upload ${1:+--upload-port "$1"}; echo "flashed $SKETCH" ;;
esac
