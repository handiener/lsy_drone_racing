#!/usr/bin/env bash
# sweep_agents.sh — run rl_race W&B sweep agents on the CIT room PCs (one agent per GPU).
#
#   sweep_agents.sh scan   [--rooms "9 10 11 12"]
#   sweep_agents.sh start  SWEEP (--top N | --hosts "nc-9-1-1 nc-9-1-2") [--hours H] [--force] [--dry-run]
#   sweep_agents.sh status [SWEEP] [--rooms ...]
#   sweep_agents.sh stop   SWEEP [--hosts ...] [--dry-run]
#
# SWEEP is ENTITY/PROJECT/SWEEP_ID as printed by
#   pixi run -e gpu python -m lsy_drone_racing.control.rl_race.sweep --machine X --create FILE.yaml
#
# Each agent runs in a detached tmux session "rlsweep-<last 8 chars of the sweep id>" on its host:
#   pixi run -e gpu python -m lsy_drone_racing.control.rl_race.sweep --machine <room-row-pc> \
#       --sweep SWEEP [--hours H]
# with its output in lsy_drone_racing/control/rl_race/outputs/logs/<host>_<id8>.log. The sessions
# keep running after you log out. This script itself only starts, inspects or stops them.
#
# From a git worktree without its own pixi environment, set PIXI_MANIFEST to the main checkout's
# pyproject.toml: the agent then runs `pixi run --manifest-path $PIXI_MANIFEST` with
# PYTHONPATH=<worktree>, so the worktree's code runs in the main checkout's environment. The
# sweep YAML's command must then call `python` (the activated environment), not `pixi run`.
#
# Requirements: `ssh nc-<room>-<row>-<pc>` works non-interactively from where you run this (a room
# PC with a key in the shared ~/.ssh/authorized_keys, or lxhalle / your Mac with a forwarded agent),
# and the project directory is on the shared home (same path everywhere). The agents run whatever
# is checked out in that directory when each trial starts: do not switch branches while a sweep runs.
#
# Host choice (scan, --top): known room layout, read-only probes (nvidia-smi, who, loadavg, tmux).
# A GPU is free if nobody else has compute processes on it, its mean utilization is <= 10 % and
# at least 15000 MiB VRAM are free (an idle RTX 5080). Ranking: room 9 (RTX 5090) first, then free VRAM, fewer logged-in
# users, lower load.

set -u
ROOMS="${ROOMS:-9 10 11 12}"
PARALLEL="${PARALLEL:-12}"
CONNECT_TIMEOUT="${CONNECT_TIMEOUT:-5}"
HARD_TIMEOUT="${HARD_TIMEOUT:-25}"
MIN_FREE_MIB="${MIN_FREE_MIB:-15000}"  # an idle RTX 5080 (16 GB) shows ~15.8 GiB free
MAX_UTIL="${MAX_UTIL:-10}"
PROJECT="${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOG_DIR="$PROJECT/lsy_drone_racing/control/rl_race/outputs/logs"
PIXI="${PIXI:-$(command -v pixi || echo "$HOME/.pixi/bin/pixi")}"
PIXI_MANIFEST="${PIXI_MANIFEST:-}"
ME="$(id -un)"
LOCAL="$(hostname -s)"

die() { echo "error: $*" >&2; exit 2; }

room_layout() {  # PCs per row (verified 2026-11-07)
  case "$1" in
    9) echo "3 3 3 3 3" ;;   # RTX 5090
    10) echo "4 4 4 4" ;;    # RTX 5080
    11) echo "4 5 6" ;;      # RTX 5080
    12) echo "5 5" ;;        # RTX 5080
    *) die "unknown room $1" ;;
  esac
}

hosts_in_rooms() {
  local room row n pc
  for room in $1; do
    row=0
    for n in $(room_layout "$room"); do
      row=$((row + 1))
      for pc in $(seq 1 "$n"); do echo "nc-$room-$row-$pc"; done
    done
  done
}

# Run a command on a host (locally if it is this PC), with a hard timeout.
on_host() {
  local host="$1"; shift
  if [ "$host" = "$LOCAL" ]; then
    timeout "$HARD_TIMEOUT" bash -c "$*"
  else
    timeout "$HARD_TIMEOUT" ssh -n -o BatchMode=yes -o ConnectTimeout="$CONNECT_TIMEOUT" \
      -o StrictHostKeyChecking=accept-new -o LogLevel=ERROR "$host" "$*"
  fi
}

PROBE='
o=$(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader,nounits 2>&1) \
  && echo "GPU|$o" || echo "GPUERR|$(echo "$o" | head -1)"
for i in 1 2 3 4 5; do
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | sed "s/^/UTIL|/"
  sleep 0.3
done
nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r pid; do
  echo "PROC|$(ps -o user= -p "$pid" 2>/dev/null || echo "?")"
done
echo "USERS|$(who | awk "{print \$1}" | sort -u | tr "\n" " ")"
echo "LOAD|$(cut -d" " -f1 /proc/loadavg)"
echo "SESS|$(tmux ls -F "#{session_name}" 2>/dev/null | grep "^rlsweep-" | tr "\n" " ")"'

probe_one() {  # host outdir
  local out
  if out=$(on_host "$1" "$PROBE" 2>&1) && grep -q '^LOAD|' <<<"$out"; then
    printf 'OK\n%s\n' "$out" >"$2/$1"
  else
    printf 'FAIL|%s\n' "$(tail -1 <<<"$out" | cut -c1-70)" >"$2/$1"
  fi
}

# scan_table ROOMS -> TSV rows: host gpu free util users foreign_procs sessions eligible note key
scan_table() {
  local tmp host
  tmp=$(mktemp -d)
  export -f probe_one on_host
  export PROBE HARD_TIMEOUT CONNECT_TIMEOUT LOCAL
  hosts_in_rooms "$1" | xargs -P "$PARALLEL" -I{} bash -c 'probe_one "$1" "$2"' _ {} "$tmp"
  for host in $(hosts_in_rooms "$1"); do
    [ -f "$tmp/$host" ] || continue
    if [ "$(head -1 "$tmp/$host")" != "OK" ]; then
      printf '%s\t-\t-\t-\t-\t-\t-\tno\t%s\t9\n' "$host" "$(head -1 "$tmp/$host" | cut -d'|' -f2-)"
      continue
    fi
    awk -F'|' -v h="$host" -v me="$ME" -v minfree="$MIN_FREE_MIB" -v maxutil="$MAX_UTIL" '
      /^GPU\|/ { split($2, g, /, */); name = g[1]; sub(/^NVIDIA GeForce /, "", name); free = g[3] - g[2] }
      /^GPUERR\|/ { name = "nvidia-smi error"; free = -1 }
      /^UTIL\|/ { us += $2; uc++ }
      /^PROC\|/ { if ($2 != me) foreign++; else mine++ }
      /^USERS\|/ { users = $2; gsub(/^ +| +$/, "", users); nu = (users == "" ? 0 : split(users, x, " ")) }
      /^LOAD\|/ { load = $2 }
      /^SESS\|/ { sess = $2; gsub(/^ +| +$/, "", sess) }
      END {
        util = uc ? int(us / uc + 0.5) : -1
        ok = (free >= minfree && util >= 0 && util <= maxutil && foreign + 0 == 0 && sess == "")
        room = substr(h, 4, index(substr(h, 4), "-") - 1)
        key = sprintf("%d %08d %02d %06.2f", room == "9" ? 0 : 1, 99999999 - free, nu, load)
        printf "%s\t%s\t%s\t%s%%\t%s\t%d\t%s\t%s\t-\t%s\n", h, name, free, util,
               (nu ? users : "-"), foreign + 0, (sess == "" ? "-" : sess), (ok ? "yes" : "no"), key
      }' "$tmp/$host"
  done
  rm -rf "$tmp"
}

print_table() {
  { printf 'HOST\tGPU\tFREE_MiB\tUTIL\tUSERS\tFOREIGN_PROCS\tRLSWEEP_SESSIONS\tFREE?\tNOTE\n'
    sort -t$'\t' -k8,8r -k10,10 | cut -f1-9; } | column -t -s$'\t'
}

session_of() { local id="${1##*/}"; echo "rlsweep-${id: -8}"; }
label_of() { echo "${1#nc-}"; }

parse_common() {  # sets HOSTS TOP HOURS DRY
  HOSTS=""; TOP=""; HOURS=""; DRY=0; FORCE=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --hosts) HOSTS="$2"; shift 2 ;;
      --top) TOP="$2"; shift 2 ;;
      --hours) HOURS="$2"; shift 2 ;;
      --rooms) ROOMS="$2"; shift 2 ;;
      --dry-run) DRY=1; shift ;;
      --force) FORCE=1; shift ;;  # --hosts: start even where the scan says not free
      *) die "unknown option $1" ;;
    esac
  done
}

cmd_scan() {
  parse_common "$@"
  echo "Scanning rooms $ROOMS ..." >&2
  if [ "${RAW:-0}" = 1 ]; then scan_table "$ROOMS"; else scan_table "$ROOMS" | print_table; fi  # RAW=1: TSV
}

cmd_start() {
  local sweep="${1:-}"; shift || true
  [[ "$sweep" == */*/* ]] || die "start needs ENTITY/PROJECT/SWEEP_ID"
  parse_common "$@"
  [ -n "$HOSTS" ] || [ -n "$TOP" ] || die "start needs --top N or --hosts \"...\""
  local session; session=$(session_of "$sweep")
  local rows; rows=$(scan_table "$ROOMS")
  if [ -n "$TOP" ]; then
    HOSTS=$(awk -F'\t' '$8 == "yes"' <<<"$rows" | sort -t$'\t' -k10,10 | head -n "$TOP" | cut -f1 | tr '\n' ' ')
    [ -n "$HOSTS" ] || die "no free GPU found in rooms $ROOMS"
    local n_found; n_found=$(wc -w <<<"$HOSTS")
    [ "$n_found" -ge "$TOP" ] || echo "note: only $n_found free GPU(s) of $TOP requested" >&2
  fi
  [ -z "$HOURS" ] || [[ "$HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]] || die "--hours must be a number"
  local commit dirty
  commit=$(git -C "$PROJECT" rev-parse --short HEAD)
  dirty=$(git -C "$PROJECT" status --porcelain --untracked-files=no | head -1)
  echo "Project $PROJECT at $(git -C "$PROJECT" rev-parse --abbrev-ref HEAD) $commit${dirty:+ (UNCOMMITTED CHANGES)}"
  [ -z "$dirty" ] || echo "warning: agents will run the uncommitted working tree" >&2
  local host label log remote hours_arg="" started=0
  local manifest_arg="" pythonpath=""
  if [ -n "$PIXI_MANIFEST" ]; then
    [ -f "$PIXI_MANIFEST" ] || die "PIXI_MANIFEST $PIXI_MANIFEST not found"
    manifest_arg="--manifest-path '$PIXI_MANIFEST' "
    pythonpath="PYTHONPATH='$PROJECT' "
  fi
  [ -n "$HOURS" ] && hours_arg="--hours $HOURS"
  for host in $HOSTS; do
    local row; row=$(awk -F'\t' -v h="$host" '$1 == h' <<<"$rows")
    if [ -n "$row" ] && [ "$(cut -f8 <<<"$row")" != "yes" ] && [ -z "$TOP" ] && [ $FORCE -eq 0 ]; then
      if [ "$(cut -f9 <<<"$row")" != "-" ]; then
        echo "skip $host: $(cut -f9 <<<"$row")" >&2
      else
        echo "skip $host: not free (GPU $(cut -f2 <<<"$row"), free $(cut -f3 <<<"$row") MiB," \
          "util $(cut -f4 <<<"$row"), others' GPU processes $(cut -f6 <<<"$row")," \
          "sessions $(cut -f7 <<<"$row"))" >&2
      fi
      continue
    fi
    label=$(label_of "$host")
    log="$LOG_DIR/${host}_${session#rlsweep-}.log"
    remote="cd '$PROJECT' && mkdir -p '$LOG_DIR' && \
if tmux has-session -t '$session' 2>/dev/null; then echo 'session exists'; exit 3; fi && \
tmux new-session -d -s '$session' \"$pythonpath'$PIXI' run $manifest_arg-e gpu python -m lsy_drone_racing.control.rl_race.sweep \
--machine '$label' --sweep '$sweep' $hours_arg 2>&1 | tee -i -a '$log'\" && echo started"
    if [ $DRY -eq 1 ]; then
      echo "[dry-run] $host: $remote"
    else
      echo "$host: $(on_host "$host" "$remote" 2>&1 | tail -1)"
      started=$((started + 1))
    fi
  done
  [ $DRY -eq 1 ] || echo "Started $started agent(s) in tmux session '$session'. Logs: $LOG_DIR"
}

cmd_status() {
  local sweep=""
  if [ $# -gt 0 ] && [[ "$1" != --* ]]; then sweep="$1"; shift; fi
  parse_common "$@"
  local rows; rows=$(scan_table "$ROOMS")
  local want=""; [ -n "$sweep" ] && want=$(session_of "$sweep")
  local found=0 host sess log
  while IFS=$'\t' read -r host _ _ util _ _ sess _ _ _; do
    [ "$sess" = "-" ] || [ -z "$sess" ] && continue
    for s in $sess; do
      [ -n "$want" ] && [ "$s" != "$want" ] && continue
      found=1
      log="$LOG_DIR/${host}_${s#rlsweep-}.log"
      printf '%-12s %-18s GPU %-5s %s\n' "$host" "$s" "$util" \
        "$(tail -c 2000 "$log" 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -1 | cut -c1-90)"
    done
  done <<<"$rows"
  [ $found -eq 1 ] || echo "No rlsweep sessions${want:+ named $want} in rooms $ROOMS."
}

cmd_stop() {
  local sweep="${1:-}"; shift || true
  [[ "$sweep" == */*/* ]] || die "stop needs ENTITY/PROJECT/SWEEP_ID"
  parse_common "$@"
  local session; session=$(session_of "$sweep")
  if [ -z "$HOSTS" ]; then
    HOSTS=$(scan_table "$ROOMS" | awk -F'\t' -v s="$session" 'index(" " $7 " ", " " s " ")' | cut -f1 | tr '\n' ' ')
  fi
  [ -n "$HOSTS" ] || { echo "No host runs $session (use --hosts to clean up orphaned trials)."; return; }
  # The W&B agent starts each trial in its own process group, so Ctrl-C in the tmux session
  # does not reach it (and a dying agent leaves it orphaned). Find the trial by the sweep id in
  # its environment instead: SIGINT its process group, then SIGTERM/SIGKILL if it hangs.
  local id="${sweep##*/}"
  local cmd="pids=\$(for p in /proc/[0-9]*; do [ -O \"\$p\" ] && grep -qzx 'WANDB_SWEEP_ID=$id' \"\$p/environ\" 2>/dev/null && echo \"\${p#/proc/}\"; done)
groups=\$(for p in \$pids; do ps -o pgid= -p \"\$p\" 2>/dev/null; done | tr -d ' ' | sort -u)
tmux send-keys -t '$session' C-c 2>/dev/null
for g in \$groups; do kill -INT -- \"-\$g\" 2>/dev/null; done
alive() { for p in \$pids; do kill -0 \"\$p\" 2>/dev/null && return 0; done; return 1; }
for i in \$(seq 90); do alive || break; sleep 1; done
if alive; then for g in \$groups; do kill -TERM -- \"-\$g\" 2>/dev/null; done; sleep 20; fi
if alive; then for g in \$groups; do kill -KILL -- \"-\$g\" 2>/dev/null; done; how=killed; else how=interrupted; fi
tmux kill-session -t '$session' 2>/dev/null
echo \"\$(echo \$pids | wc -w) trial process(es) \${how}, session $session closed\""
  local host
  for host in $HOSTS; do
    if [ $DRY -eq 1 ]; then
      echo "[dry-run] $host:"; echo "$cmd" | sed 's/^/    /'
    else
      echo "$host: $(HARD_TIMEOUT=180 on_host "$host" "$cmd" 2>&1 | tail -1)"
    fi
  done
  [ $DRY -eq 1 ] || echo "Interrupted trials are marked crashed in W&B; their checkpoints stay."
}

case "${1:-}" in
  scan) shift; cmd_scan "$@" ;;
  start) shift; cmd_start "$@" ;;
  status) shift; cmd_status "$@" ;;
  stop) shift; cmd_stop "$@" ;;
  -h | --help | "") sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) die "unknown command $1 (scan | start | status | stop)" ;;
esac
