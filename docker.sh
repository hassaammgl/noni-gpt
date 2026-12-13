#!/usr/bin/env bash
# docker.sh - convenience wrapper around the noni-gpt compose service.
#
# Environment overrides work exactly like compose, e.g.:
#   GRAD_STEPS=20000 GRAD_PRESET=medium ./docker.sh up
#
# Note: `restart` keeps the container's current environment. Use `up` for
# changed GRAD_* values (compose recreates the container automatically).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

SERVICE="noni"
CONTAINER="noni-gpt"

usage() {
    cat <<'EOF'
Usage: ./docker.sh <command>

  up, start     Start the training container (applies changed GRAD_* vars)
  down, stop    Stop it gracefully; the trainer saves its resume state
  restart       Restart it (re-scans data/*.txt for a changed corpus)
  rebuild       Rebuild the image from source, then start
  status, ps    Show container state
  logs [n]      Follow logs (default: last 100 lines)
  progress      Tail the newest run's metrics CSV
  corpus        List the .txt files the entrypoint will collect
  stats         Live CPU / RAM usage
  shell, sh     Open bash inside the container
  help          This message
EOF
}

die() { echo "error: $*" >&2; exit 1; }

need_docker() {
    command -v docker >/dev/null 2>&1 || die "docker is not installed"
}

latest_metrics() {
    ls -t runs/*_metrics.csv 2>/dev/null | head -1
}

cmd="${1:-help}"
shift || true

case "$cmd" in
    up|start)
        need_docker
        docker compose up -d "$@"
        ;;
    down|stop)
        need_docker
        docker compose down "$@"
        ;;
    restart)
        need_docker
        docker compose restart "$@"
        ;;
    rebuild)
        need_docker
        docker compose up -d --build "$@"
        ;;
    status|ps)
        need_docker
        docker compose ps "$@"
        ;;
    logs)
        need_docker
        docker compose logs -f --no-color --tail "${1:-100}"
        ;;
    progress)
        f="$(latest_metrics)"
        [[ -n "$f" ]] || die "no metrics CSV under runs/"
        echo "file: $f"
        tail -20 "$f"
        ;;
    corpus)
        count=0
        while IFS= read -r path; do
            count=$((count + 1))
            printf '%10s  %s\n' "$(wc -c < "$path")" "$path"
        done < <(find data -type f -iname '*.txt' 2>/dev/null | LC_ALL=C sort)
        [[ "$count" -gt 0 ]] || die "no .txt files under data/"
        echo
        find data -type f -iname '*.txt' -exec wc -c {} + 2>/dev/null \
            | awk -v n="$count" '$NF != "total" { bytes += $1 }
                   END { printf "%d files, %.1f MB total\n", n, bytes / 1048576 }'
        ;;
    stats)
        need_docker
        docker stats "$CONTAINER"
        ;;
    shell|sh)
        need_docker
        docker compose exec "$SERVICE" bash
        ;;
    help|-h|--help)
        usage
        ;;
    *)
        usage >&2
        die "unknown command '$cmd'"
        ;;
esac
