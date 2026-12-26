#!/bin/sh
# Build the wheel. The native `ashva` binary is compiled first and bundled as a
# script, because maturin packages either a library or a binary, not both.
set -eu
cd "$(dirname "$0")"

# Some cargo packages (nix, devbox) hide their rustc; maturin needs one on PATH.
if ! command -v rustc >/dev/null && [ -x "$HOME/.cargo/bin/rustc" ]; then
    PATH="$HOME/.cargo/bin:$PATH"
fi
# A nix `cc` hard-codes a /nix/store loader into the binary; prefer the system's.
case "$(readlink -f "$(command -v cc || echo /)")" in
    /nix/*) [ -x /usr/bin/cc ] && export RUSTFLAGS="${RUSTFLAGS:-} -Clinker=/usr/bin/cc" ;;
esac

cargo build --release --features cli --bin ashva
mkdir -p ashva.data/scripts
exe=""
[ -f target/release/ashva.exe ] && exe=.exe
cp "target/release/ashva$exe" ashva.data/scripts/
maturin build --release --out dist "$@"
