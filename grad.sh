#!/usr/bin/env bash
# Compatibility shim. The interactive menu is noni.sh; this keeps old
# `./grad.sh` invocations working.
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/noni.sh" "$@"
