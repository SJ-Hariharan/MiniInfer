# Source before running cargo locally: `source ./env.sh`
# Puts Homebrew's rustup first on PATH when present and uses a project-local CARGO_HOME
# when `.cargo-home/` exists (keeps the registry inside the project for sandboxed builds).
_mi_root="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
if [ -d /opt/homebrew/opt/rustup/bin ]; then
  export PATH="/opt/homebrew/opt/rustup/bin:$PATH"
fi
if [ -d "$_mi_root/.cargo-home" ]; then
  export CARGO_HOME="$_mi_root/.cargo-home"
fi
unset _mi_root
