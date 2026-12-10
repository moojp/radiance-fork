#!/bin/sh
# gt_tail_bench.sh -- the GPU tail's two-row table on the FLEET-YAML surface, one command a model.
#
#   row 1  streaming   the fleet's model entry with NO gpu-tail key at all: its routed experts that
#                      do not fit the rank card are streamed from the pinned host pool by that card
#   row 2  gpu tail    the same entry plus `gpu-tail`, which puts the mirrored experts on the second
#                      card's VRAM, where that card computes them
#
# Usage
#   tools/gt_tail_bench.sh --fleet ../radiance_gpu_tail.yaml --model qwen4-35b-a3b
#   tools/gt_tail_bench.sh --fleet ../radiance_flash_tail.yaml --model qwen3.8-next-flash
#   tools/gt_tail_bench.sh --fleet F [--model M] --dry-run     print both files and the commands
#   tools/gt_tail_bench.sh --fleet F --arms streaming          one arm only (a re-measure, or a
#                                                              build that cannot load the other file)
#   tools/gt_tail_bench.sh --fleet F --no-check                do not stop at a file the engine
#                                                              refuses: the arm then fails at the
#                                                              engine's own refusal, which is what
#                                                              a row has to show
#   tools/gt_tail_bench.sh --fleet F --diag RADIANCE_GPU_TAIL_NO=post
#                                                              pass ONE diagnostic variable to the
#                                                              server (the harness unsets the whole
#                                                              tail list, so a diagnostic has to be
#                                                              named to reach it). The row is marked
#                                                              a DIAGNOSTIC: armed is required, an
#                                                              engagement count is not, and no delta.
#   tools/gt_tail_bench.sh --fleet F --check-row               the CHECK gate: gpu-tail-check on,
#                                                              the tail arm only, graded on the
#                                                              engine's `CHECK passed: rel L2`
#                                                              line. NOT a throughput row.
#   tools/gt_tail_bench.sh --grade LOG --arm tail|streaming    grade a log, start nothing
#   tools/gt_tail_bench.sh --selftest                          prove the grader refuses a mechanism
#                                                              that never engaged; starts nothing
#
# WHY THIS SCRIPT AND NOT tools/gt_matrix.sh
# ------------------------------------------
# gt_matrix.sh is the four-arm matrix of the ENV surface, and on this surface its central assumption
# is dead: it switches an arm with `env -u ... RADIANCE_GPU_TAIL=0`, and it hard-codes the model
# blocks (and their two container paths) that it assembles a run file from. Here an arm is a YAML
# difference -- the same entry with the gpu-tail keys and without them -- and the model block is the
# operator's, not the script's. Adapting it would have meant replacing both of those, i.e. rewriting
# the two halves that decide what a row is, and keeping 600 lines of table writer around the result.
#
# What it keeps, because it was right (and is what a row is graded on):
#   * readiness is /health == 200 plus the model named by /v1/models, never a sleep -- and on top of
#     that /health?model=<id>, which is the only readiness signal that means "this model is Open"
#     in a file that names more than one model (core/server/front.cpp, Front::health);
#   * GT_WARMUPS discarded generations before GT_RUNS measured ones, at the MEASURED length: the
#     heat engine moves experts by what a pass routes, and a 32-token warm-up would warm a routing
#     history the measured pass never walks;
#   * the prefix cache is reset before every measured request and the response's own cache_n must be
#     0, which proves the wipe happened instead of trusting it;
#   * `usage.completion_tokens` must equal the requested length (ignore_eos), so a generation that
#     stopped at EOS is a FAILED row, not a short window that reads as fast;
#   * the row's own server.log decides whether its mechanism ran. Tail: `gpu tail armed on card` and
#     a `gpu tail: <N> layer-pass(es)` summary with N > 0. Streaming: no `gpu tail armed` and no
#     `cpu tail armed` line at all. A row that did not engage its mechanism prints FAILED and the
#     engine's own line -- never a number;
#   * teardown is SIGTERM to THIS SCRIPT'S OWN CHILD and the wait is honoured (both summaries are
#     printed at close, so a SIGKILL destroys the evidence a row is graded on). It never signals by
#     pattern: another agent's radiance may be in flight, and one running at all is a reason to
#     refuse to start, not to kill;
#   * both cards' VRAM and the host's available RAM must come back to the pre-row baseline.
#
# What it does NOT keep: the four arms, the env switches, the baked-in model blocks, the box-drawing
# table writer, and `GT_SPEC` (the speculative window is a key of the operator's entry now; rewriting
# it here would make the row a different plan from the fleet's).
#
# THE ARMS ARE DERIVED, NEVER HAND-MAINTAINED
# -------------------------------------------
# Both files come from ONE fleet, in one pass, and differ only inside the named model's entry:
#
#   streaming.yaml = the fleet with every gpu-tail* key removed from that entry
#   tail.yaml      = the fleet with the gpu-tail keys written into that entry, right after `model:`
#
# Every other byte is copied verbatim, and the script ASSERTS it: the diff between the two files may
# contain nothing but gpu-tail lines, the streaming file may contain none at all, and the two files
# must have the same line count outside the arm. So the two rows are an A/B of the mechanism, not a
# comparison of two plans.
#
# The values are the fleet's own (`gpu-tail`, -budget-mib, -reserve-mib, -max-experts, -profile).
# GT_TAIL_DEV / _BUDGET_MIB / _RESERVE_MIB / _MAX / _PROFILE override one, for a sweep; a key that
# neither the fleet nor an override names is OMITTED, so the engine's own default applies and the
# file says so by saying nothing. `gpu-tail` itself has no engine default: it is the device under
# test, so if the entry does not name it and GT_TAIL_DEV does not either, this refuses to run.
#
# `gpu-tail-check` is the one value the harness always writes: `off`. With it on, the rank card also
# computes the tail's rows and the merge compares them, which doubles the work the row measures --
# it is the validation pass (docs/GPU-TAIL-BENCH.md S5), not a measurement. If the fleet asks for
# `on`, the fact is printed and the row runs with it off.
#
# A NOTE ON THE CPU ARM
# ---------------------
# With `gpu-tail` set the engine disables the CPU arm (the two are exclusive for now), so this script
# never sets RADIANCE_CPU_TAIL and a tail row may legitimately print `cpu tail armed ... at most 0
# experts a layer` and `cpu tail: armed but never engaged` -- the arm is opened for the tail's
# mailbox, core/runtime/gputail.cpp. What a tail row must NOT do is give that arm work: a
# `cpu tail: <N> layers` line with N >= 1 fails the row, because then it is measuring two mechanisms.
#
# A row is FAILED (and prints no number) on: no /health 200 within GT_READY_TIMEOUT; the model absent
# from /v1/models; the model not Open after the warm-ups; a warm-up that produced no tokens or no
# decode; any measured request that failed, carried no timings, reported cache_n != 0, or reported
# completion_tokens != GT_MAX_TOKENS; the mechanism absent per the witnesses above; a child that did
# not exit on SIGTERM within GT_STOP_TIMEOUT; or a card or the host holding more than the slack
# after teardown. The first failure of an arm is printed with the engine's own line.
#
# Output lands in $GT_OUT (default $TMPDIR/gt-tail-bench/<UTC>): per model the two generated files
# with their sha256, per arm a server.log plus every request and response, rows.tsv, and table-<model>.md
# ready to paste. Exit status: 0 both arms ran and were consistent; 1 an arm FAILED; 2 bad usage, a
# missing prerequisite, or a fleet the engine refuses (the line is quoted).
#
# Env (all optional)
#   GT_BIN GT_OUT GT_WARMUPS GT_RUNS GT_MAX_TOKENS GT_SEED GT_READY_TIMEOUT GT_STOP_TIMEOUT
#   GT_REQUEST_TIMEOUT GT_VRAM_SLACK_MIB GT_RAM_SLACK_MIB GT_TAIL_DEV GT_TAIL_BUDGET_MIB
#   GT_TAIL_RESERVE_MIB GT_TAIL_MAX GT_TAIL_PROFILE
#
# The idiom is the repository's own (tools/gt_matrix.sh, scripts/serve-common.sh): POSIX sh, curl,
# jq, one server at a time, the method in the header where the number is read, and the settings that
# decide a number printed with it. Sources: docs/GPU-TAIL-BENCH.md (the rig and the protocol) and
# docs/GPU-TAIL-BENCH-YAML.md (this surface).
set -eu
set -f      # no globbing: word lists below rely on splitting alone
# printf/sort/awk are compared and printed as numbers: a locale with a comma decimal separator makes
# `printf %.2f 280.66` a hard error, so the harness runs in C for every process it starts.
LC_ALL=C
export LC_ALL

# ============================================================================ what it is told

ROOT=$(cd "$(dirname "$0")/.." && pwd)
BUILD=${BUILD:-$ROOT/build}
BIN=${GT_BIN:-$BUILD/bin/radiance}

WARMUPS=${GT_WARMUPS:-3}
RUNS=${GT_RUNS:-5}
MAXTOK=${GT_MAX_TOKENS:-256}
SEED=${GT_SEED:-1234}
READY_TIMEOUT=${GT_READY_TIMEOUT:-1800}
STOP_TIMEOUT=${GT_STOP_TIMEOUT:-180}
REQ_TIMEOUT=${GT_REQUEST_TIMEOUT:-2400}
VRAM_SLACK_B=$(( ${GT_VRAM_SLACK_MIB:-512} * 1048576 ))   # mem_info_vram_used is in bytes
RAM_SLACK_KIB=$(( ${GT_RAM_SLACK_MIB:-2048} * 1024 ))     # MemAvailable is in kB

GT_TAIL_DEV=${GT_TAIL_DEV:-}
GT_TAIL_BUDGET_MIB=${GT_TAIL_BUDGET_MIB:-}
GT_TAIL_RESERVE_MIB=${GT_TAIL_RESERVE_MIB:-}
GT_TAIL_MAX=${GT_TAIL_MAX:-}
GT_TAIL_PROFILE=${GT_TAIL_PROFILE:-}

FLEET=""
MODEL=""
OUT=${GT_OUT:-}
ARMSEL=both
NOCHECK=0
CHECKROW=0
DIAG_ENV=""
DIAG_MODE=0
TAIL_CHECK_VALUE=off
DRYRUN=0
GRADE_LOG=""
GRADE_ARM=""
SELFTEST=0

SRV_PID=""

# Every variable a previous arm could have left in the operator's shell, unset for both arms. The
# old surface is dead, but a stray variable in the environment of a run that reports "no tail" is
# exactly the kind of quiet lie this script exists to prevent.
CLEAR="\
-u RADIANCE_CPU_TAIL -u RADIANCE_CPU_TAIL_MAX -u RADIANCE_CPU_TAIL_THREADS \
-u RADIANCE_CPU_TAIL_CHECK -u RADIANCE_CPU_TAIL_WATCHDOG_MS -u RADIANCE_CPU_TAIL_MAX_TIMEOUTS \
-u RADIANCE_CPU_TAIL_IDLE_MS -u RADIANCE_CPU_TAIL_CPU0 -u RADIANCE_CPU_TAIL_TEST_STALL \
-u RADIANCE_CPU_TAIL_TEST_STALL_AFTER -u RADIANCE_GPU_TAIL -u RADIANCE_GPU_TAIL_BUDGET_MIB \
-u RADIANCE_GPU_TAIL_MIB -u RADIANCE_GPU_TAIL_RESERVE_MIB -u RADIANCE_GPU_TAIL_MAX \
-u RADIANCE_GPU_TAIL_CHECK -u RADIANCE_GPU_TAIL_VERIFY -u RADIANCE_GPU_TAIL_PROFILE \
-u RADIANCE_GPU_TAIL_SPLIT -u RADIANCE_GPU_TAIL_IDLE_US -u RADIANCE_GPU_TAIL_NO"

# ============================================================================ output

say()  { printf '%s\n' "$*"; }
log()  { [ -n "$OUT" ] && [ -d "$OUT" ] && printf '%s\n' "$*" >> "$OUT/bench.log"; return 0; }
note() { log "$*"; say "$*"; }
warn() { printf 'WARN  %s\n' "$*" >&2; log "WARN $*"; }
usage_die() { printf 'gt_tail_bench: %s\n' "$*" >&2; printf 'try: tools/gt_tail_bench.sh -h\n' >&2; exit 2; }
die() {
    printf '\nFAILED: %s\n' "$*" >&2
    log "FAILED: $*"
    printf 'logs: %s\n' "${OUT:-none}" >&2
    exit 2
}
have() { command -v "$1" >/dev/null 2>&1; }
now_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
first12() { printf '%s' "$1" | cut -c1-12; }
sha12() { first12 "$(sha256sum "$1" | cut -d' ' -f1)"; }

# ============================================================================ numbers

mean_of() { awk '{ s += $1; n += 1 } END { if (n > 0) printf "%.2f\n", s / n; else print "-" }' "$1"; }
min_of()  { sort -n "$1" | sed -n 1p | awk '{ printf "%.2f", $1 }'; }
max_of()  { sort -n "$1" | sed -n '$p' | awk '{ printf "%.2f", $1 }'; }
# (row - baseline) / baseline, with the sign kept: on this rig the tail has measured at parity or
# worse, and a table that can only print improvements is not measuring.
delta_pct() {   # delta_pct VALUE BASELINE
    awk -v v="$1" -v b="$2" 'BEGIN {
        if (b == "" || b + 0 <= 0 || v == "") { print "-"; exit }
        printf "%+.1f%%", (v - b) * 100.0 / b }'
}

# ============================================================================ the rig
#
# VRAM is read from sysfs, not from rocm-smi: a file read cannot perturb the device a run is timing
# and it works while another process holds the cards. (rocm-smi is called once around each model's
# run for the operator's own record; the two agree to the byte on this box.) The cards are NOT
# assumed to be in HIP order -- DRM numbering is the reverse here -- so a snapshot names the DRM card
# and its total, and the assertions are per card, whichever is which.

drm_used()  { cat "/sys/class/drm/$1/device/mem_info_vram_used" 2>/dev/null || echo 0; }
drm_total() { cat "/sys/class/drm/$1/device/mem_info_vram_total" 2>/dev/null || echo 0; }
mem_avail_kib() { awk '/^MemAvailable:/ { print $2 }' /proc/meminfo; }
mib() { echo $(( $1 / 1048576 )); }

drm_cards() {
    i=0
    while [ "$i" -lt 8 ]; do
        [ -r "/sys/class/drm/card$i/device/mem_info_vram_total" ] && printf 'card%s\n' "$i"
        i=$((i + 1))
    done
}

snapshot_mem() {   # snapshot_mem FILE
    {
        for c in $(drm_cards); do
            printf 'vram_%s_b %s\n' "$c" "$(drm_used "$c")"
        done
        printf 'mem_avail_kib %s\n' "$(mem_avail_kib)"
    } > "$1"
}

# The context is dropped by the kernel when the process's last reference goes, which is a moment
# AFTER the process has been reaped -- a snapshot taken on the instant of exit reads a clean teardown
# as a 2 GiB leak. Poll until the cards are back, and only then decide.
settle_rig() {   # settle_rig BEFORE AFTERFILE -> 0 the cards came back, 1 still holding
    i=0
    while [ "$i" -lt 30 ]; do
        snapshot_mem "$2"
        [ -z "$(vram_leak_of "$1" "$2")" ] && return 0
        i=$((i + 1)); sleep 1
    done
    return 1
}

# What a row's teardown failed to release. Empty means clean. A card that holds more than the slack
# over its baseline is a leaked context -- with 12.8 GB total, 512 MiB and a desktop, that is fatal.
# VRAM is graded strictly and the row FAILS on it: a card that did not come back is a leaked
# context, and the tail card drives this box's desktop. Host RAM is ADVISORY: MemAvailable on this
# machine drifts by several GiB with no radiance running at all (45.2 -> 37.1 GiB across one
# evening), so failing a row on it would score the box, not the mechanism. It is printed with the
# row and in the witness instead.
vram_leak_of() {   # vram_leak_of BEFORE AFTER -> MiB held over the baseline, or nothing
    awk -v vs="$VRAM_SLACK_B" '
        NR == FNR { b[$1] = $2; next }
        $1 ~ /^vram_/ && $2 - b[$1] > vs {
            printf "%s holds %d MiB more than before the run", $1, ($2 - b[$1]) / 1048576; exit }
    ' "$1" "$2"
}
ram_gap_of() {   # ram_gap_of BEFORE AFTER -> MiB short of the baseline, or nothing
    awk -v ms="$RAM_SLACK_KIB" '
        NR == FNR { b[$1] = $2; next }
        $1 == "mem_avail_kib" && b[$1] - $2 > ms {
            printf "%d", (b[$1] - $2) / 1024; exit }
    ' "$1" "$2"
}

# The cards, once, for the header: DRM name, total, used now.
cards_line() {
    for c in $(drm_cards); do
        printf '%s %s MiB total, %s MiB used; ' "$c" \
            "$(mib "$(drm_total "$c")")" "$(mib "$(drm_used "$c")")"
    done
}

# Is the child still there? `kill -0` says yes for a ZOMBIE, so read /proc. A teardown that polled
# kill -0 would burn the whole stop timeout and then report a clean exit as a leak.
alive() {   # alive PID
    [ -n "${1:-}" ] || return 1
    if [ -r "/proc/$1/stat" ]; then
        s=$(sed 's/.*) //' "/proc/$1/stat" 2>/dev/null | cut -d' ' -f1 || echo X)
        [ -n "$s" ] && [ "$s" != Z ] && [ "$s" != X ] && return 0
        return 1
    fi
    kill -0 "$1" 2>/dev/null
}

# A running engine, found by its COMM (the executable's basename), not by a pattern over command
# lines: a shell that merely mentions bin/radiance -- an editor, a grep, one of this script's own
# callers -- would otherwise look like another agent's benchmark and block the run. `-x` is exact
# and cannot match this script, whose comm is the shell's.
foreign_radiance() { pgrep -x radiance 2>/dev/null || true; }

# ============================================================================ the fleet, as text
#
# One parser for one question: where does the named model's entry start and end, and what does a key
# inside it say? The fleet is the operator's file; nothing here rewrites it, and the only lines ever
# added or removed are gpu-tail ones.

# block_list FILE -> "name start end", one line an entry of `models:`
block_list() {
    awk '
        function keyname(s) { s = substr(s, 3); sub(/:.*$/, "", s); return s }
        /^[[:space:]]*models:[[:space:]]*(#.*)?$/ { inm = 1; next }
        inm && /^[^[:space:]#]/ { if (inb != "") print inb, s, NR - 1; inm = 0; inb = ""; next }
        inm && /^  [A-Za-z0-9_.][^:[:space:]]*:/ {
            if (inb != "") print inb, s, NR - 1
            inb = keyname($0); s = NR; next
        }
        END { if (inb != "") print inb, s, NR }
    ' "$1"
}

model_span() {   # model_span FILE MODEL -> "start end" or empty
    block_list "$1" | awk -v m="$2" '$1 == m { print $2, $3; exit }'
}

# A model-level key's value, comment and quotes stripped. Empty when the entry does not name it.
model_field() {   # model_field FILE MODEL KEY
    sp=$(model_span "$1" "$2")
    [ -n "$sp" ] || return 0
    set -- "$1" "$3" $sp
    awk -v k="$2" -v s="$3" -v e="$4" '
        NR >= s && NR <= e && $0 ~ ("^    " k ":") {
            v = $0
            sub("^    " k ":[[:space:]]*", "", v)
            sub(/[[:space:]]+#.*$/, "", v)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
            gsub(/^["\047]|["\047]$/, "", v)
            print v; exit }
    ' "$1"
}

model_name_of_fleet() { block_list "$1" | awk 'NF >= 1 { print $1 }'; }

# server_key FILE KEY: a key of the top-level `server:` section.
server_key() {   # server_key FILE KEY
    awk -v k="$2" '
        /^server:[[:space:]]*(#.*)?$/ { s = 1; next }
        s && /^[^[:space:]#]/ { s = 0 }
        s && $0 ~ ("^  " k ":") {
            v = $0
            sub("^  " k ":[[:space:]]*", "", v)
            sub(/[[:space:]]+#.*$/, "", v)
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
            gsub(/^["\047]|["\047]$/, "", v)
            print v; exit }
    ' "$1"
}

# ---------------------------------------------------------------------------- the derivation

# derive_arms FLEET MODEL STREAMING_OUT TAIL_OUT: one pass, two files, and only gpu-tail lines differ.
derive_arms() {
    : > "$3"
    : > "$4"
    awk -v m="$2" -v fb="$3" -v ft="$4" \
        -v tdev="$TAIL_DEV_SPEC" -v tmib="$TAIL_MIB" -v trsv="$TAIL_RSV" \
        -v tmax="$TAIL_MAX" -v tprof="$TAIL_PROFILE" -v tcheck="$TAIL_CHECK_VALUE" '
    function keyname(s) { s = substr(s, 3); sub(/:.*$/, "", s); return s }
    function tailkeys() {
        print "    gpu-tail: " tdev > ft
        if (tmib  != "") print "    gpu-tail-budget-mib: " tmib > ft
        if (trsv  != "") print "    gpu-tail-reserve-mib: " trsv > ft
        if (tmax  != "") print "    gpu-tail-max-experts: " tmax > ft
        print "    gpu-tail-check: " tcheck > ft
        if (tprof != "") print "    gpu-tail-profile: " tprof > ft
    }
    /^[[:space:]]*models:[[:space:]]*(#.*)?$/ { inm = 1; print > fb; print > ft; next }
    inm && /^[^[:space:]#]/ { inm = 0; cur = ""; print > fb; print > ft; next }
    inm && /^  [A-Za-z0-9_.][^:[:space:]]*:/ {
        cur = keyname($0); print > fb; print > ft; next
    }
    cur == m {
        if ($0 ~ /^    (gpu-tail|gpu-tail-budget-mib|gpu-tail-reserve-mib|gpu-tail-max-experts|gpu-tail-check|gpu-tail-profile):/) next
        print > fb
        print > ft
        if ($0 ~ /^    model:/) { tailkeys(); seen = 1 }
        next
    }
    { print > fb; print > ft }
    END { if (!seen) exit 4 }
    ' "$1" || return $?
}

# Does the fleet name this entry at all, and is it the only one? (A one-model file is preloaded and
# required for /health -- core/fleet/config.h, ModelEntry::preloads -- which is what makes /health a
# real readiness gate rather than "the listener is up". A multi-model file is allowed, but then
# /health is answered over parked models too, so /health?model=<id> is the gate that matters.)
fleet_models() { block_list "$1" | awk 'NF >= 1 { printf "%s ", $1 }'; }

# ============================================================================ http

CURL_CFG=""
setup_curl() {   # setup_curl RUNFILE
    API_KEY=""
    if [ -n "$(server_key "$1" api-key 2>/dev/null)" ]; then
        API_KEY=$(server_key "$1" api-key)
    else
        envname=$(server_key "$1" api-key-env 2>/dev/null || true)
        if [ -n "${envname:-}" ]; then
            eval "API_KEY=\${$envname:-}"
        fi
    fi
    CURL_CFG=""
    if [ -n "$API_KEY" ]; then
        printf 'header = "Authorization: Bearer %s"\n' "$API_KEY" > "$OUT/curl.cfg"
        CURL_CFG="--config $OUT/curl.cfg"
    fi
}

# curl writes `%{http_code}` as "000" when it cannot connect at all, so the code is read once and
# normalised: `|| echo 000` after it would make the answer "000000", which is not "000" and turns a
# closed port into "something is listening".
# shellcheck disable=SC2086  # CURL_CFG is a word list, deliberately
http_code() {   # http_code PATH
    c=$(curl -sS -m 15 -o /dev/null -w '%{http_code}' $CURL_CFG "http://$HOST:$PORT$1" 2>/dev/null) || true
    printf '%s' "${c:-000}"
}
api_get() { curl -sS -m 30 $CURL_CFG "$@"; }

post_json() {   # post_json PATH REQFILE RESPFILE -> the HTTP code on stdout
    c=$(curl -sS --max-time "$REQ_TIMEOUT" -X POST $CURL_CFG \
            -H 'Content-Type: application/json' --data @"$2" -o "$3" -w '%{http_code}' \
            "http://$HOST:$PORT$1" 2>/dev/null) || true
    printf '%s' "${c:-000}"
}

# /health is the process; /health?model=<id> is THIS model (200 only in State::Open). Asking the
# second does not load it, so it is a gate on the warm-ups having loaded it, not a trigger.
wait_ready() {   # wait_ready PID LOG
    i=0
    while [ "$i" -lt "$READY_TIMEOUT" ]; do
        if ! alive "$1"; then
            say "      the server exited while starting; last lines of $2:"
            tail -n 25 "$2" | sed 's/^/        /'
            say "      the engine's first refusal: $(engine_line "$2")"
            ROWFAIL="the server exited before it answered /health"
            return 1
        fi
        if [ "$(http_code /health)" = 200 ]; then
            ids=$(api_get "http://$HOST:$PORT/v1/models" 2>/dev/null \
                  | jq -r '.data[]?.id' 2>/dev/null | tr '\n' ' ' || true)
            case " $ids " in
                *" $MODEL "*) READY=1; return 0 ;;
                *) say "      /health is 200 but /v1/models lists '$ids', not '$MODEL'" ;;
            esac
        fi
        i=$((i + 2)); sleep 2
    done
    say "      no readiness after ${READY_TIMEOUT}s (last /health $(http_code /health)); last lines of $2:"
    tail -n 25 "$2" | sed 's/^/        /'
    ROWFAIL="no /health 200 within ${READY_TIMEOUT}s"
    return 1
}

# ============================================================================ the engine's own line
#
# A FAILED row quotes the engine rather than diagnosing for it: `gpu tail off: ...` says why, and so
# does `E FILE:LINE: ...` or a load refusal. First match wins, truncated to a cell.

engine_line() {   # engine_line LOG
    [ -f "$1" ] || { echo ""; return 0; }
    grep -m1 -E '(gpu tail off:|cpu tail off:|^E |not a key|no routed expert|did not fit|refused by)' "$1" \
        | cut -c1-220 || true
}

# ============================================================================ what the mechanism said
#
# The row is graded on the server's own log, never on the environment that was set. A tail that
# armed and was never asked says nothing in its own defence, which is why the ENGAGEMENT count, not
# the armed line, is the test for a tail row.

armed_gpu()  { grep -c 'gpu tail armed on card' "$1" 2>/dev/null || true; }
# The CPU arm has two admissible lines in this tree: the old `cpu tail armed (...)`, and -- since the
# tail became a YAML key -- `cpu tail mailbox opened (...) for the GPU tail only: the CPU arm claims
# no expert (gpu-tail is set, and the two arms are exclusive)`. A baseline row may print NEITHER:
# either one means an arm this row does not name exists in the process.
armed_cpu()  { grep -c -E 'cpu tail armed|cpu tail mailbox opened' "$1" 2>/dev/null || true; }
gpu_card_of() { sed -n 's/.*gpu tail armed on card \([0-9][0-9]*\).*/\1/p' "$1" 2>/dev/null | sed -n 1p; }

# The largest layer-pass count the engine's own summaries carry. Two lines report it and both are
# anchored on their whole shape, because four other `gpu tail:` lines contain the word layer-passes
# and a count that is NOT engagement (host_skip, quiet passes, passes never posted):
#   close     rank 0: gpu tail: 1689 layer-passes, 1.24 experts and 1.48 rows a pass, ...
#   periodic  rank 0: gpu tail (card 0, gfx1031): 412 layer-passes, 1.30 rows and 1.10 experts a pass, ...
engaged_gpu() {   # engaged_gpu LOG
    [ -f "$1" ] || return 0
    {
        sed -n 's/.*gpu tail: \([0-9][0-9]*\) layer-passes, [0-9][0-9.]* experts and [0-9][0-9.]* rows a pass.*/\1/p' "$1"
        sed -n 's/.*gpu tail (card [0-9][0-9]*, [^)]*): \([0-9][0-9]*\) layer-passes, [0-9][0-9.]* rows and [0-9][0-9.]* experts a pass.*/\1/p' "$1"
    } | sort -n | sed -n '$p'
}
engaged_cpu() {   # engaged_cpu LOG: the most layers the CPU arm computed
    [ -f "$1" ] || return 0
    sed -n 's/.*cpu tail: \([0-9][0-9]*\) layers.*/\1/p' "$1" | sort -n | sed -n '$p'
}
line_of() {   # line_of PATTERN LOG -> one line, safe in a markdown cell
    [ -f "$2" ] || { echo ""; return 0; }
    grep -F "$1" "$2" 2>/dev/null | sed -n 1p | cut -c1-230 | tr '|' '/'
}

# Why a tail row has no tail in it. The two answers are different: a `gpu tail` line means the code
# ran and refused, and says why; no line at all means nothing reached it.
no_gpu_reason() {   # no_gpu_reason LOG
    if grep -q 'gpu tail' "$1" 2>/dev/null; then
        echo "the GPU tail never armed; the engine says: $(engine_line "$1")"
    else
        echo "the GPU tail never armed, and the log holds no 'gpu tail' line at all: nothing opened it (the entry's gpu-tail key reaches core/engine_bringup.cpp's gt_open call, and gt_open needs a host pool to mirror from)"
    fi
}

# grade_arm ARM LOG -> 0 the arm is the configuration it claims; 1 it is not (GRADE_REASON says why).
# GRADE_WIT is what will be quoted beside the number. Pure log reading: no server, no card.
grade_arm() {   # grade_arm streaming|tail LOG
    GRADE_REASON=""
    GRADE_WIT=""
    ga_arm=$1
    ga_log=$2
    [ -f "$ga_log" ] || { GRADE_REASON="no server log at $ga_log"; return 1; }
    ga_gpu=$(armed_gpu "$ga_log")
    ga_cpu=$(armed_cpu "$ga_log")
    ga_egpu=$(engaged_gpu "$ga_log")
    ga_ecpu=$(engaged_cpu "$ga_log")

    if [ "$ga_arm" = streaming ]; then
        if [ "${ga_gpu:-0}" -gt 0 ]; then
            GRADE_REASON="a tail armed in the streaming baseline: $(line_of 'gpu tail armed' "$ga_log")"
            return 1
        fi
        if [ "${ga_cpu:-0}" -gt 0 ]; then
            GRADE_REASON="a tail armed in the streaming baseline: $(line_of 'cpu tail' "$ga_log")"
            return 1
        fi
        GRADE_WIT="no 'gpu tail armed' line and no CPU-arm line of any kind: the card streamed its experts from the host pool"
        return 0
    fi

    # the tail arm
    if [ "${ga_gpu:-0}" -eq 0 ]; then
        GRADE_REASON=$(no_gpu_reason "$ga_log")
        return 1
    fi
    GRADE_WIT=$(line_of 'gpu tail armed on card' "$ga_log")
    ga_card=$(gpu_card_of "$ga_log")
    if [ -n "${EXPECT_DEV:-}" ] && [ -n "$ga_card" ] && [ "$ga_card" != "$EXPECT_DEV" ]; then
        GRADE_REASON="the tail armed on card $ga_card, and the file names gpu-tail: $TAIL_DEV_SPEC (rank 0 = $EXPECT_DEV)"
        return 1
    fi
    if [ -z "$ga_egpu" ] || [ "$ga_egpu" -lt 1 ]; then
        if [ "$DIAG_MODE" = 1 ]; then
            # A diagnostic row drops one body of the tail's work on purpose: an engagement count of 0
            # is the point of RADIANCE_GPU_TAIL_NO=post|worker, not a failed row.
            GRADE_WIT="$GRADE_WIT / layer-passes: ${ga_egpu:-0} (diagnostic: $DIAG_ENV)"
        else
            if [ -n "$ga_egpu" ]; then
                GRADE_REASON="the GPU tail armed and posted $ga_egpu layer-passes: the mechanism never engaged"
            else
                GRADE_REASON="the GPU tail armed and posted no layer-pass summary at all: the mechanism never engaged"
            fi
            return 1
        fi
    else
        GRADE_WIT="$GRADE_WIT / $(grep -m1 -E 'gpu tail(: | \(card [0-9]+, [^)]*\): )[0-9]+ layer-passes' "$ga_log" | cut -c1-230 | tr '|' '/')"
    fi
    if [ -n "$ga_ecpu" ] && [ "$ga_ecpu" -ge 1 ]; then
        GRADE_REASON="the CPU arm computed $ga_ecpu layer(s) in the tail row: this is the two-arm row, not the tail's"
        return 1
    fi
    # The CHECK gate (--check-row). The engine compares the tail's rows against the rank card's and
    # says so at close; a gate that compared no row proves nothing, and on this mechanism the honest
    # bar is exact: anything but 0.000e+00 is a finding, whatever the engine's 1e-3 tolerance says.
    if [ "$CHECKROW" = 1 ]; then
        cr_no=$(grep -m1 'CHECK mode was on and the merge compared NO row' "$ga_log" 2>/dev/null || true)
        if [ -n "$cr_no" ]; then
            GRADE_REASON="the CHECK compared NO row: $(printf '%s' "$cr_no" | cut -c1-230 | tr '|' '/')"
            return 1
        fi
        cr_bad=$(grep -m1 "the tail's rows do not match the rank card's" "$ga_log" 2>/dev/null || true)
        if [ -n "$cr_bad" ]; then
            GRADE_REASON="the tail's rows do not match the rank card's: $(printf '%s' "$cr_bad" | cut -c1-230 | tr '|' '/')"
            return 1
        fi
        cr_line=$(grep -m1 'gpu tail: CHECK passed' "$ga_log" 2>/dev/null || true)
        if [ -z "$cr_line" ]; then
            GRADE_REASON="the CHECK row printed no 'CHECK passed' line at close: the gate did not run"
            return 1
        fi
        cr_rel=${cr_line#*rel L2 }
        cr_rel=${cr_rel%%,*}
        cr_rows=${cr_line#* over }
        cr_rows=${cr_rows%% *}
        if [ -z "$cr_rel" ] || [ -z "$cr_rows" ]; then
            GRADE_REASON="the CHECK line could not be read: $(printf '%s' "$cr_line" | cut -c1-230 | tr '|' '/')"
            return 1
        fi
        if awk -v r="$cr_rel" 'BEGIN { exit !(r + 0 > 0) }'; then
            GRADE_REASON="the CHECK row is NONZERO: $(printf '%s' "$cr_line" | cut -c1-230 | tr '|' '/')"
            return 1
        fi
        GRADE_WIT="$GRADE_WIT / $(printf '%s' "$cr_line" | cut -c1-230 | tr '|' '/')"
    fi
    GRADE_REASON=""
    return 0
}

# ============================================================================ the workload
#
# Three fixed passages, byte-identical in every row and every model, rotated across the measured
# generations so the routing the heat engine sees is not one prompt's history. What a prompt costs
# is the same in both arms of a model, so the comparison holds; the token count is in the table.

prompt_file() { echo "$OUT/prompts/$1.txt"; }

write_prompts() {
    mkdir -p "$OUT/prompts"
    cat > "$(prompt_file p1)" <<'EOF'
The warehouse ledger of the northern depot was kept in three parts, and the clerk who inherited it
insisted that the parts be read together or not at all. The first recorded what arrived: a date, a
shelf, a part number, and the count the driver claimed on the loading sheet. The second recorded
what left, in the same form, so that the two could be subtracted when the quarter closed and the
difference would be the depot's own error rather than the road's. The third was the only one the
clerk wrote himself, and it held nothing but exceptions: a pallet found open, a count that would not
reconcile, a driver whose sheet disagreed with the shelf twice in the same month. He said the third
part was the only one worth reading, because the first two were written by people who wanted the
numbers to agree and the third was written by someone who already knew they did not.

Reconstruct the clerk's rule for what belongs in the third part, and say what the first two parts
are for. Answer in two sentences.
EOF
    cat > "$(prompt_file p2)" <<'EOF'
A ring buffer of eight blocks serves two producers. Each producer publishes a sequence number and
then writes its payload, and the consumer claims a block only after both producers' numbers for that
block have been observed. The rule that makes this safe is not that the numbers are equal, but that
the consumer's observation of them is ordered after their publication, so the load of the sequence
number is acquire and the store of it is release. A consumer that reads the second producer's number
before the first has published sees an older sequence and simply does not claim that block; a
consumer that treats the two numbers as a single counter and compares the maximum is wrong in a way
that only appears when one producer stalls for longer than a block's lifetime.

Explain why comparing the maximum of the two sequence numbers is unsafe, and name the failure that
appears when one producer stalls. Answer in two sentences.
EOF
    cat > "$(prompt_file p3)" <<'EOF'
Two cards are asked to serve one model whose routed experts do not fit on either. The first card
reads an expert's bytes at about a terabyte a second when the expert is in its own memory, and at
about twenty-five gigabytes a second when the expert is in the host's, because that path crosses a
link that was never meant to be a memory bus. The second card has fewer bytes of memory and reads
slower, but it reads them locally. The arithmetic that decides where an expert belongs is therefore
not how much memory a home has but how fast that home hands over the bytes.

State the rule that decides where an expert belongs, and say why a home that only stores rather than
computes is worth nothing. Answer in two sentences.
EOF
}

build_request() {   # build_request PROMPT_FILE OUT_JSON
    jq -n --rawfile p "$1" --arg m "$MODEL" --argjson n "$MAXTOK" --argjson s "$SEED" \
        '{ model: $m, prompt: $p, max_tokens: $n, temperature: 0, seed: $s,
           ignore_eos: true, stream: false, n: 1 }' > "$2"
}

# The fields are the engine's own (core/server/completions.cpp): predicted_n is the decode token
# count, there is no decode_n -- a harness that gropes for a field the response never carries reads
# as "no decode tokens" on every run, which is worse than no check at all.
req_tsv() {   # req_tsv JSON -> one TSV line, "-" for a field the response does not carry
    jq -r '[ (.timings.predicted_per_second // "-"), (.timings.predicted_n // "-"),
             (.timings.predicted_ms // "-"), (.timings.prompt_n // "-"),
             (.timings.cache_n // "-"), (.usage.completion_tokens // "-"),
             (.timings.ttft_ms // "-") ] | map(tostring) | @tsv' "$1" 2>/dev/null
}

# The fixed workload, checked rather than assumed. A generation that stopped at EOS is a shorter
# window that reads fast; a prompt served from the cache measures the cache. Both are FAILED rows.
bad_measured() {   # bad_measured TSV WANT_TOKENS -> a reason, or nothing
    awk -F'\t' -v want="$2" '
        NF < 7 { print "the response carries no timings object"; exit }
        $1 == "-" || $1 + 0 <= 0 { print "no decode rate (timings.predicted_per_second)"; exit }
        $2 == "-" || $2 + 0 <= 0 { print "no decode tokens (timings.predicted_n)"; exit }
        $5 == "-" { print "the response carries no timings.cache_n, so the harness cannot prove the prompt was cold (a run file with prefix-cache-mib: 0 does not report it)"; exit }
        $5 + 0 != 0 { printf "cache_n=%s, so the prompt was not cold after /reset_prefix_cache", $5; exit }
        $6 == "-" || $6 + 0 != want { printf "completion_tokens=%s, expected %d (ignore_eos)", $6, want; exit }
    ' "$1"
}
bad_warmup() {   # bad_warmup TSV -> a reason, or nothing
    awk -F'\t' '
        NF < 7 { print "the response carries no timings object"; exit }
        $1 == "-" || $1 + 0 <= 0 { print "no decode rate"; exit }
        $6 == "-" || $6 + 0 <= 0 { print "the generation produced no tokens"; exit }
    ' "$1"
}

# ============================================================================ teardown
#
# SIGTERM to our own child and the wait honoured: both arms print their summaries at close
# (Ctx::gt_close, ct_close), so a SIGKILL destroys the evidence the row is graded on. Nothing here
# ever signals by pattern: on this rig another agent's radiance may be in flight.

stop_child() {
    [ -n "${SRV_PID:-}" ] || return 0
    if ! alive "$SRV_PID"; then wait "$SRV_PID" 2>/dev/null || true; SRV_PID=""; return 0; fi
    kill -TERM "$SRV_PID" 2>/dev/null || true
    i=0
    while [ "$i" -lt "$STOP_TIMEOUT" ]; do
        alive "$SRV_PID" || break
        i=$((i + 1)); sleep 1
    done
    if alive "$SRV_PID"; then
        warn "pid $SRV_PID did not exit on SIGTERM within ${STOP_TIMEOUT}s: SIGKILL. Both summaries are printed at close, so this arm has no witness"
        kill -KILL "$SRV_PID" 2>/dev/null || true
        sleep 2
        wait "$SRV_PID" 2>/dev/null || true
        SRV_PID=""
        ROWFAIL="${ROWFAIL:-the process did not exit on SIGTERM within ${STOP_TIMEOUT}s, so its shutdown summary was lost}"
        return 1
    fi
    wait "$SRV_PID" 2>/dev/null || true
    SRV_PID=""
    return 0
}
cleanup() { stop_child >/dev/null 2>&1 || true; }
trap cleanup EXIT INT TERM HUP

# ============================================================================ one arm, one process

RES_STREAM_OP=skipped; RES_STREAM_DEC="-"; RES_STREAM_LO="-"; RES_STREAM_HI="-"
RES_STREAM_RUNS="0/$RUNS"; RES_STREAM_WIT=""
RES_TAIL_OP=skipped;   RES_TAIL_DEC="-";   RES_TAIL_LO="-";   RES_TAIL_HI="-"
RES_TAIL_RUNS="0/$RUNS";   RES_TAIL_WIT=""

set_result() {   # set_result ARM OP DEC LO HI RUNS WIT
    case $1 in
    streaming)
        RES_STREAM_OP=$2; RES_STREAM_DEC=$3; RES_STREAM_LO=$4
        RES_STREAM_HI=$5; RES_STREAM_RUNS=$6; RES_STREAM_WIT=$7 ;;
    tail)
        RES_TAIL_OP=$2; RES_TAIL_DEC=$3; RES_TAIL_LO=$4
        RES_TAIL_HI=$5; RES_TAIL_RUNS=$6; RES_TAIL_WIT=$7 ;;
    esac
}

run_arm() {   # run_arm streaming|tail RUNFILE
    ra_arm=$1
    ra_file=$2
    ra_dir=$MDIR/$ra_arm
    ra_log=$ra_dir/server.log
    ROWFAIL=""
    GRADE_WIT=""
    mkdir -p "$ra_dir"
    : > "$ra_dir/rates.txt"
    : > "$ra_log"

    say ""
    if [ "$ra_arm" = tail ]; then
        say "   -- arm gpu-tail   (gpu-tail: $TAIL_DEV_SPEC)"
    else
        say "   -- arm streaming  (no gpu-tail key in '$MODEL')"
    fi

    # One process at a time on this rig, and never another agent's: this script signals only its own
    # child, so a radiance already running is a reason to stop, not to kill.
    foreign=$(foreign_radiance)
    if [ -n "$foreign" ]; then
        ROWFAIL="a radiance this script did not start is running (pid $(printf '%s' "$foreign" | tr '\n' ' ')); this rig is timed by one process at a time"
    elif [ "$(http_code /health)" != 000 ]; then
        ROWFAIL="something already answers on $HOST:$PORT, and an arm needs the port to itself"
    fi
    if [ -n "$ROWFAIL" ]; then
        say "      FAILED  $ROWFAIL"
        set_result "$ra_arm" failed - - - "0/$RUNS" "$ROWFAIL"
        note "arm $ra_arm FAILED: $ROWFAIL"
        return 0
    fi

    snapshot_mem "$ra_dir/before"

    # shellcheck disable=SC2086  # CLEAR is a word list, deliberately
    env $CLEAR RADIANCE_LOG=info $DIAG_ENV "$BIN" --config "$ra_file" > "$ra_log" 2>&1 &
    SRV_PID=$!

    ra_ok=1
    if ! wait_ready "$SRV_PID" "$ra_log"; then
        ra_ok=0
    fi

    # ---- GT_WARMUPS discarded generations: the heat engine moves experts by what a pass routes, so
    # the first generations of a series are not steady state. Same length as the measured ones: a
    # short warm-up would warm a routing history the measured pass never walks.
    w=0
    while [ "$ra_ok" = 1 ] && [ "$w" -lt "$WARMUPS" ]; do
        w=$((w + 1))
        if ! alive "$SRV_PID"; then ROWFAIL="the server died during warm-up $w"; ra_ok=0; break; fi
        case $((w % 3)) in 1) wp=p1 ;; 2) wp=p2 ;; *) wp=p3 ;; esac
        build_request "$(prompt_file "$wp")" "$ra_dir/warmup$w.req"
        code=$(post_json /v1/completions "$ra_dir/warmup$w.req" "$ra_dir/warmup$w.json")
        if [ "$code" != 200 ]; then
            ROWFAIL="warm-up $w failed (HTTP $code): $(jq -r '.error.message // .message // empty' "$ra_dir/warmup$w.json" 2>/dev/null | cut -c1-160)"
            ra_ok=0; break
        fi
        req_tsv "$ra_dir/warmup$w.json" > "$ra_dir/warmup$w.tsv"
        why=$(bad_warmup "$ra_dir/warmup$w.tsv")
        if [ -n "$why" ]; then ROWFAIL="warm-up $w: $why"; ra_ok=0; break; fi
        say "      warm-up $w (discarded): $(printf '%.2f' "$(awk -F'\t' '{ print $1 }' "$ra_dir/warmup$w.tsv")") tok/s, $(awk -F'\t' '{ print $6 }' "$ra_dir/warmup$w.tsv") tokens"
    done

    # The model is Open only after something asked for it, in a file that does not preload it. This
    # is the per-model readiness gate: /health is the process, /health?model= is this model.
    if [ "$ra_ok" = 1 ]; then
        hc=$(http_code "/health?model=$MODEL")
        if [ "$hc" != 200 ]; then
            ROWFAIL="the model is not Open after the warm-ups (/health?model=$MODEL answered $hc)"
            ra_ok=0
        fi
    fi

    # ---- the measured generations
    r=0
    while [ "$ra_ok" = 1 ] && [ "$r" -lt "$RUNS" ]; do
        r=$((r + 1))
        if ! alive "$SRV_PID"; then ROWFAIL="the server died before measured run $r"; ra_ok=0; break; fi
        case $(( (r - 1) % 3 )) in 0) rp=p1 ;; 1) rp=p2 ;; *) rp=p3 ;; esac
        # Cold: wipe the prefix cache before every measured request and require the response's own
        # cache_n to be 0. Stronger than starting with the cache off: it also proves the wipe
        # happened, and the cache's own VRAM is in the plan in both arms, so it cannot bias this.
        post_json /reset_prefix_cache /dev/null "$ra_dir/run$r.reset" > /dev/null
        build_request "$(prompt_file "$rp")" "$ra_dir/run$r.req"
        code=$(post_json /v1/completions "$ra_dir/run$r.req" "$ra_dir/run$r.json")
        if [ "$code" != 200 ]; then
            ROWFAIL="run $r failed (HTTP $code): $(jq -r '.error.message // .message // empty' "$ra_dir/run$r.json" 2>/dev/null | cut -c1-160)"
            ra_ok=0; break
        fi
        req_tsv "$ra_dir/run$r.json" > "$ra_dir/run$r.tsv"
        why=$(bad_measured "$ra_dir/run$r.tsv" "$MAXTOK")
        if [ -n "$why" ]; then ROWFAIL="run $r: $why"; ra_ok=0; break; fi
        rate=$(awk -F'\t' '{ print $1 }' "$ra_dir/run$r.tsv")
        printf '%s\n' "$rate" >> "$ra_dir/rates.txt"
        say "      run $r  $(printf '%8.2f' "$rate") tok/s   prompt $(awk -F'\t' '{ print $4 }' "$ra_dir/run$r.tsv") tokens, $(awk -F'\t' '{ print $6 }' "$ra_dir/run$r.tsv") out, cache_n $(awk -F'\t' '{ print $5 }' "$ra_dir/run$r.tsv")"
    done

    # ---- always: stop the child and prove the rig came back
    RAM_ADV=""
    stop_child || true
    if [ -f "$ra_dir/before" ]; then
        if ! settle_rig "$ra_dir/before" "$ra_dir/after"; then
            leak=$(vram_leak_of "$ra_dir/before" "$ra_dir/after")
            ROWFAIL="${ROWFAIL:+$ROWFAIL; }teardown did not release a card: ${leak:-still holding after 30 s}"
        fi
        RAM_ADV=$(ram_gap_of "$ra_dir/before" "$ra_dir/after")
        [ -z "$RAM_ADV" ] || say "      advisory: host RAM $RAM_ADV MiB below the pre-arm value (MemAvailable on this box drifts several GiB with no radiance running; VRAM is graded strictly, this is not)"
    fi

    # ---- did the arm's mechanism run? asked of the log, never of the file that was written
    if [ -z "$ROWFAIL" ]; then
        if ! grade_arm "$ra_arm" "$ra_log"; then
            ROWFAIL=$GRADE_REASON
            GRADE_WIT=""
        fi
    fi

    n_got=$(wc -l < "$ra_dir/rates.txt" | tr -d ' ')
    if [ -z "$ROWFAIL" ] && [ "$n_got" -lt "$RUNS" ]; then
        ROWFAIL="only $n_got of $RUNS measured runs completed"
    fi

    if [ -n "$ROWFAIL" ]; then
        say "      FAILED  $ROWFAIL"
        why=$(engine_line "$ra_log")
        [ -z "$why" ] || say "      engine: $why"
        printf '%s\tFAILED\t-\t-\t-\t%s\t%s\n' "$ra_arm" "$n_got/$RUNS" "$ROWFAIL" >> "$RA_TSV"
        set_result "$ra_arm" failed - - - "$n_got/$RUNS" "$ROWFAIL"
        note "arm $ra_arm FAILED: $ROWFAIL"
        return 0
    fi

    ra_dec=$(mean_of "$ra_dir/rates.txt")
    ra_lo=$(min_of "$ra_dir/rates.txt")
    ra_hi=$(max_of "$ra_dir/rates.txt")
    # The minimum and maximum are beside the mean because this box is shared: a neighbour's build can
    # cost a generation a quarter of its rate, and a series that is not stationary cannot separate a
    # mechanism from a neighbour. Said out loud rather than averaged away.
    sp=$(awk -v lo="$ra_lo" -v hi="$ra_hi" -v md="$ra_dec" 'BEGIN {
        if (md + 0 <= 0) { print 0; exit }
        printf "%.1f", (hi - lo) * 100.0 / md }')
    awk -v s="$sp" 'BEGIN { exit !(s + 0 > 10) }' && \
        warn "$ra_arm: the measured generations spread ${sp}% of their mean (min $ra_lo, max $ra_hi): this box is shared, and a difference between arms smaller than that is not separable here"

    # The witness beside the number: what the engine said about itself, cut to a cell.
    [ -z "$RAM_ADV" ] || GRADE_WIT="$GRADE_WIT / advisory: host RAM $RAM_ADV MiB below the pre-arm value"
    say "      decode: mean $ra_dec tok/s, min $ra_lo, max $ra_hi, over $n_got runs"
    say "      witness: $GRADE_WIT"
    printf '%s\tok\t%s\t%s\t%s\t%s\t%s\n' "$ra_arm" "$ra_dec" "$ra_lo" "$ra_hi" \
        "$n_got/$RUNS" "$GRADE_WIT" >> "$RA_TSV"
    set_result "$ra_arm" ok "$ra_dec" "$ra_lo" "$ra_hi" "$n_got/$RUNS" "$GRADE_WIT"
    note "arm $ra_arm ok mean $ra_dec [$ra_lo..$ra_hi] over $n_got runs"
    return 0
}

# ============================================================================ the table

arm_diff_summary() {
    n=$(grep -c '^    gpu-tail' "$MDIR/streaming.yaml" 2>/dev/null || true)
    v=$(grep -c '^    gpu-tail' "$MDIR/tail.yaml" 2>/dev/null || true)
    printf '%s gpu-tail line(s) removed from the streaming entry, %s written into the tail entry; every other line byte-identical (`diff -u` in `arms.diff`)' \
        "$n" "$v"
}

tail_config_desc() {
    s=""
    [ -n "$TAIL_DEV_SPEC" ] && s="$s\`gpu-tail: $TAIL_DEV_SPEC\` "
    [ -n "$TAIL_MIB" ]     && s="$s\`gpu-tail-budget-mib: $TAIL_MIB\` "
    [ -n "$TAIL_RSV" ]     && s="$s\`gpu-tail-reserve-mib: $TAIL_RSV\` "
    [ -n "$TAIL_MAX" ]     && s="$s\`gpu-tail-max-experts: $TAIL_MAX\` "
    s="$s\`gpu-tail-check: $TAIL_CHECK_VALUE\` "
    [ -n "$TAIL_PROFILE" ] && s="$s\`gpu-tail-profile: $TAIL_PROFILE\` "
    printf '%s' "$s"
}

row_cell() {   # row_cell NAME OP DEC LO HI DELTA RUNS WIT
    case $2 in
    ok)      printf '| %s | %s | %s | %s | %s | %s | %s |\n' "$1" "$3" "$4" "$5" "$6" "$7" "$8" ;;
    skipped) printf '| %s | not run | | | | - | - |\n' "$1" ;;
    *)       printf '| %s | FAILED | | | | %s | %s |\n' "$1" "$7" "$8" ;;
    esac
}

write_table() {   # write_table MODEL
    t=$OUT/table-$1.md
    dlt="-"
    if [ "$DIAG_MODE" = 1 ]; then
        dlt="(diagnostic)"
    elif [ "$CHECKROW" = 1 ]; then
        dlt="(check row)"
    elif [ "$RES_STREAM_OP" = ok ] && [ "$RES_TAIL_OP" = ok ]; then
        dlt=$(delta_pct "$RES_TAIL_DEC" "$RES_STREAM_DEC")
    fi
    {
        echo "### $1 -- streaming against the GPU tail"
        echo ""
        echo "\`radiance $VER\` git \`$GIT_SHA\`$( [ "$GIT_DIRTY" = 0 ] || echo " (+$GIT_DIRTY dirty files)") -- $(now_utc)"
        echo ""
        echo "| | |"
        echo "|---|---|"
        echo "| fleet | \`$FLEET\` sha256 \`$(sha12 "$FLEET")\` |"
        echo "| streaming file | \`$MDIR/streaming.yaml\` sha256 \`$(sha12 "$MDIR/streaming.yaml")\` |"
        echo "| tail file | \`$MDIR/tail.yaml\` sha256 \`$(sha12 "$MDIR/tail.yaml")\` |"
        echo "| the arms differ by | $(arm_diff_summary) |"
        echo "| tail configuration | $(tail_config_desc) |"
        echo "| request | \`POST /v1/completions\`, max_tokens $MAXTOK, temperature 0, seed $SEED, ignore_eos true, n 1, stream false |"
        echo "| protocol | one server process an arm: $WARMUPS discarded generations, then $RUNS measured, three fixed passages rotated |"
        echo "| prefix cache | reset before every measured request, and the response's own cache_n must be 0 |"
        echo "| environment | \`RADIANCE_LOG=info\`; every RADIANCE_*_TAIL variable unset for both arms |"
        echo "| decode tok/s | \`timings.predicted_per_second\`, the engine's own window; mean, min and max over the $RUNS measured generations |"
        echo ""
        echo "| arm | decode tok/s (mean) | min | max | vs streaming | runs | witnesses (server.log, verbatim) |"
        echo "|---|---|---|---|---|---|---|"
        row_cell streaming "$RES_STREAM_OP" "$RES_STREAM_DEC" "$RES_STREAM_LO" "$RES_STREAM_HI" \
                 "(baseline)" "$RES_STREAM_RUNS" "$RES_STREAM_WIT"
        row_cell gpu-tail "$RES_TAIL_OP" "$RES_TAIL_DEC" "$RES_TAIL_LO" "$RES_TAIL_HI" \
                 "$dlt" "$RES_TAIL_RUNS" "$RES_TAIL_WIT"
        echo ""
        echo "Raw output: \`$MDIR/\` (both run files, both server logs and every request and response)."
        echo ""
    } > "$t"
    say ""
    say "   table: $t"
}

# ============================================================================ args

while [ $# -gt 0 ]; do
    case $1 in
        --fleet)    FLEET=${2:?}; shift 2 ;;
        --model)    MODEL=${2:?}; shift 2 ;;
        --out)      OUT=${2:?}; shift 2 ;;
        --arms)     ARMSEL=${2:?}; shift 2 ;;
        --no-check) NOCHECK=1; shift ;;
        --check-row) CHECKROW=1; TAIL_CHECK_VALUE=on; shift ;;
        --diag)     DIAG_ENV=$(printf '%s' "${2:?}" | tr ',' ' '); DIAG_MODE=1; shift 2 ;;
        --dry-run)  DRYRUN=1; shift ;;
        --grade)    GRADE_LOG=${2:?}; shift 2 ;;
        --arm)      GRADE_ARM=${2:?}; shift 2 ;;
        --selftest) SELFTEST=1; shift ;;
        -h|--help)
            sed -n '2,/^set -eu$/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) usage_die "unknown argument '$1'" ;;
    esac
done

case $ARMSEL in streaming|tail|both) ;; *) usage_die "--arms is streaming, tail or both, not '$ARMSEL'" ;; esac
if [ "$DIAG_MODE" = 1 ]; then
    for kv in $DIAG_ENV; do
        case $kv in
            RADIANCE_*=?*) ;;
            *) usage_die "--diag takes RADIANCE_NAME=VALUE, not '$kv'" ;;
        esac
    done
fi
# The CHECK gate is a property of the TAIL arm: with it on, the rank card also computes the tail's
# rows and the merge compares them, so the rate is not a measurement. It implies --arms tail.
if [ "$CHECKROW" = 1 ]; then
    if [ "$ARMSEL" = streaming ]; then usage_die "--check-row is the tail arm's gate; it cannot run against --arms streaming"; fi
    ARMSEL=tail
fi

have jq   || usage_die "jq is required (every measuring script in scripts/ uses it)"
have curl || usage_die "curl is required"

# ============================================================================ --grade: a log, no server

if [ -n "$GRADE_LOG" ]; then
    [ -n "$GRADE_ARM" ] || usage_die "--grade takes --arm streaming|tail"
    case $GRADE_ARM in streaming|tail) ;; *) usage_die "--arm is streaming or tail, not '$GRADE_ARM'" ;; esac
    EXPECT_DEV=""
    TAIL_DEV_SPEC=""
    if [ -n "$FLEET" ] && [ -n "$MODEL" ]; then
        [ -f "$FLEET" ] || usage_die "no fleet at $FLEET"
        TAIL_DEV_SPEC=$(model_field "$FLEET" "$MODEL" gpu-tail)
        EXPECT_DEV=$(printf '%s' "${TAIL_DEV_SPEC%%,*}" | tr -d ' ')
    fi
    [ -f "$GRADE_LOG" ] || usage_die "no log at $GRADE_LOG"
    if grade_arm "$GRADE_ARM" "$GRADE_LOG"; then
        if [ "$GRADE_ARM" = tail ]; then
            say "PASS  arm tail: the tail armed and engaged"
        else
            say "PASS  arm streaming: no tail in the baseline"
        fi
        say "      witness: $GRADE_WIT"
        exit 0
    fi
    say "FAILED  arm $GRADE_ARM: $GRADE_REASON"
    line=$(engine_line "$GRADE_LOG")
    [ -z "$line" ] || say "      engine: $line"
    exit 1
fi

# ============================================================================ --selftest: the grader
#
# A grader that has never refused anything proves nothing, and this one is about to decide whether a
# two-hour run is a result. The shapes below are the ones the engine really prints, quoted from
# core/runtime/gputail.cpp and cputail.cpp -- including the lines that carry the word layer-passes
# with a count that is NOT engagement (host_skip, quiet passes), which is why the summary anchors
# are what they are.

if [ "$SELFTEST" = 1 ]; then
    OUT=${OUT:-${TMPDIR:-/tmp}/gt-tail-bench/selftest}
    mkdir -p "$OUT"
    TAIL_DEV_SPEC=${GT_TAIL_DEV:-0}
    EXPECT_DEV=$TAIL_DEV_SPEC
    st_fail=0
    st_case() {   # st_case NAME EXPECTED ARM BODY
        st_f=$OUT/$1.log
        printf '%s\n' "$4" > "$st_f"
        if grade_arm "$3" "$st_f"; then st_got=pass; else st_got=fail; fi
        if [ "$st_got" = "$2" ]; then
            if [ "$st_got" = fail ]; then
                say "ok    $1  ($3 -> fail: $GRADE_REASON)"
            else
                say "ok    $1  ($3 -> pass)"
            fi
        else
            say "WRONG $1  ($3 -> $st_got, expected $2)${GRADE_REASON:+: $GRADE_REASON}"
            st_fail=$((st_fail + 1))
        fi
    }
    armed_cpu0='I rank 0: cpu tail armed (int8 rotated experts, AVX2 + FMA): 7 workers once a layer binds, at most 0 experts a layer, 1 pool range(s)'
    armed_gpu0='I rank 0: gpu tail armed on card 0 (gfx1031): 1934 experts in 49 of 49 routed layers, slab 9.00 GiB in slots of 4.50 MiB'
    close_ok='I rank 0: gpu tail: 1689 layer-passes, 1.24 experts and 1.48 rows a pass, 300.2 us a pass, 41.0 GB/s of expert bytes read'
    periodic='I rank 0: gpu tail (card 0, gfx1031): 412 layer-passes, 1.30 rows and 1.10 experts a pass, 22.6 us a pass'

    st_case streaming_clean pass streaming "I rank 0: loaded in 61.2 s"
    st_case streaming_with_tail fail streaming "$armed_cpu0
$armed_gpu0"
    st_case tail_never_armed fail tail "$armed_cpu0
I rank 0: gpu tail off: no routed expert of this model sits in the pinned host pool"
    st_case tail_nothing_at_all fail tail "$armed_cpu0
I rank 0: loaded in 61.2 s"
    st_case tail_armed_zero fail tail "$armed_gpu0
I rank 0: gpu tail: 0 layer-passes, 0.00 experts and 0.00 rows a pass, 0.0 us a pass, 0.0 GB/s of expert bytes read"
    st_case tail_engaged_close pass tail "$armed_gpu0
$close_ok"
    st_case tail_engaged_periodic_only pass tail "$armed_gpu0
$periodic"
    st_case tail_wrong_card fail tail "I rank 0: gpu tail armed on card 1 (gfx1201): 1934 experts in 49 of 49 routed layers, slab 9.00 GiB
$close_ok"
    st_case tail_with_cpu_work fail tail "I rank 0: cpu tail armed (int8 rotated experts, AVX2 + FMA): 7 workers once a layer binds, at most 128 experts a layer
$armed_gpu0
$close_ok
I rank 0: cpu tail: 412 layers, 1.20 experts a layer, 148.0 us a layer, merge timeouts 0; check rows 0 rel l2 0.000e+00 max abs 0.000e+00"
    # the trap the anchors exist for: a count that is not engagement
    st_case tail_only_host_skip fail tail "$armed_gpu0
I rank 0: gpu tail: 9120 layer-passes were never posted at all (no expert of the layer is in the tail and no CPU arm claims one), so the mailbox pair cost this run 0 passes of two kernel boundaries"
    st_case tail_quiet_only fail tail "$armed_gpu0
I rank 0: gpu tail: 9120 of those layer-passes were QUIET (no tail expert: nothing was published and the worker was not woken), so 0 mailboxes were served"
    say ""
    if [ "$st_fail" = 0 ]; then say "selftest: 11/11 as expected"; exit 0; fi
    say "selftest: $st_fail case(s) wrong"; exit 1
fi

# ============================================================================ preflight

[ -n "$FLEET" ] || usage_die "--fleet is required (the fleet the arms are derived from)"
[ -f "$FLEET" ] || usage_die "no fleet at $FLEET"
[ -x "$BIN" ]   || usage_die "no binary at $BIN (build the tree, or set GT_BIN=/path/to/radiance)"
[ -d "$BUILD" ] || usage_die "no build dir at $BUILD"

FLEET=$(cd "$(dirname "$FLEET")" && pwd)/$(basename "$FLEET")
MODELS_IN_FLEET=$(fleet_models "$FLEET")
[ -n "$MODELS_IN_FLEET" ] || usage_die "$FLEET names no model under models:"

if [ -z "$MODEL" ]; then
    n=$(printf '%s' "$MODELS_IN_FLEET" | wc -w | tr -d ' ')
    [ "$n" = 1 ] || usage_die "$FLEET names $n models ($MODELS_IN_FLEET): say which with --model"
    MODEL=$(printf '%s' "$MODELS_IN_FLEET" | cut -d' ' -f1)
fi
case " $MODELS_IN_FLEET " in
    *" $MODEL "*) ;;
    *) usage_die "$FLEET names no model '$MODEL' (it names: $MODELS_IN_FLEET)" ;;
esac

# The tail arm's values: the fleet's own, an override, or the engine's own default by omission.
TAIL_DEV_SPEC=${GT_TAIL_DEV:-$(model_field "$FLEET" "$MODEL" gpu-tail)}
TAIL_DEV_SPEC=$(printf '%s' "$TAIL_DEV_SPEC" | tr -d ' ')
[ -n "$TAIL_DEV_SPEC" ] || die "$FLEET's '$MODEL' entry names no gpu-tail key, and GT_TAIL_DEV is not set: the gpu-tail value IS the arm under test. Put it in the fleet ('gpu-tail: <HIP index of the tail card>') or pass GT_TAIL_DEV."
EXPECT_DEV=${TAIL_DEV_SPEC%%,*}
case $EXPECT_DEV in
    *[!0-9]*) die "gpu-tail: $TAIL_DEV_SPEC is not a device index (or a comma list of them)" ;;
esac
TAIL_MIB=${GT_TAIL_BUDGET_MIB:-$(model_field "$FLEET" "$MODEL" gpu-tail-budget-mib)}
TAIL_RSV=${GT_TAIL_RESERVE_MIB:-$(model_field "$FLEET" "$MODEL" gpu-tail-reserve-mib)}
TAIL_MAX=${GT_TAIL_MAX:-$(model_field "$FLEET" "$MODEL" gpu-tail-max-experts)}
TAIL_PROFILE=${GT_TAIL_PROFILE:-$(model_field "$FLEET" "$MODEL" gpu-tail-profile)}
FLEET_CHECK=$(model_field "$FLEET" "$MODEL" gpu-tail-check)
[ -n "$GT_TAIL_PROFILE" ] && [ ! -f "$GT_TAIL_PROFILE" ] && die "GT_TAIL_PROFILE=$GT_TAIL_PROFILE does not exist"

case $WARMUPS in *[!0-9]*|'') usage_die "GT_WARMUPS takes a whole number, not '$WARMUPS'" ;; esac
case $RUNS    in *[!0-9]*|'') usage_die "GT_RUNS takes a whole number, not '$RUNS'" ;; esac
case $MAXTOK  in *[!0-9]*|'') usage_die "GT_MAX_TOKENS takes a whole number, not '$MAXTOK'" ;; esac
[ "$RUNS" -ge 1 ] || usage_die "GT_RUNS >= 1"
[ "$RUNS" -ge 3 ] || warn "GT_RUNS=$RUNS: a mean and a min/max over fewer than three generations is not a spread"
[ "$WARMUPS" -ge 1 ] || warn "GT_WARMUPS=0: no discarded generations, so the first measured one is not steady state (the heat engine moves experts by what it routes)"

[ -n "$OUT" ] || OUT=${TMPDIR:-/tmp}/gt-tail-bench/$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT"
: > "$OUT/bench.log"
MDIR=$OUT/$MODEL
mkdir -p "$MDIR"
STREAM_YAML=$MDIR/streaming.yaml
TAIL_YAML=$MDIR/tail.yaml

# The build identity matters more than usual here: the tree carries in-flight work, so two numbers a
# day apart can be two different code bases.
GIT_SHA=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo unknown)
GIT_DIRTY=$(git -C "$ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
BIN_SHA=$(sha256sum "$BIN" | cut -d' ' -f1)
VER=$(awk '/^project\(/ { for (i = 1; i <= NF; i++) if ($i == "VERSION") { print $(i + 1); exit } }' \
        "$ROOT/CMakeLists.txt" 2>/dev/null | tr -d ')' || true)
[ -n "${VER:-}" ] || VER=unknown

# ---- both arms, from the one fleet
if ! derive_arms "$FLEET" "$MODEL" "$STREAM_YAML" "$TAIL_YAML"; then
    die "the arm derivation failed: '$MODEL' has no 'model:' key in $FLEET to insert the gpu-tail keys after"
fi
if grep -q '^    gpu-tail' "$STREAM_YAML"; then
    die "the streaming arm still carries gpu-tail lines: $(grep -n '^    gpu-tail' "$STREAM_YAML" | head -3 | tr '\n' ' ')"
fi
[ "$(grep -c '^    gpu-tail' "$TAIL_YAML" || true)" -ge 1 ] || die "the tail arm carries no gpu-tail line"
diff -u "$STREAM_YAML" "$TAIL_YAML" > "$MDIR/arms.diff" 2>&1 || true
stray=$(grep -E '^[+-][^+-]' "$MDIR/arms.diff" | grep -v 'gpu-tail' || true)
if [ -n "$stray" ]; then
    die "the two arms differ outside the gpu-tail lines, so they are not an A/B of the mechanism:
$stray"
fi
a=$(wc -l < "$STREAM_YAML"); b=$(wc -l < "$TAIL_YAML")
removed=$(grep -c '^-    gpu-tail' "$MDIR/arms.diff" || true)
added=$(grep -c '^+    gpu-tail' "$MDIR/arms.diff" || true)
[ $(( a - removed + added )) -eq "$b" ] || \
    die "the arms' line counts do not reconcile ($a - $removed + $added != $b): every other line must be byte-identical"

PORT=$(server_key "$STREAM_YAML" port); [ -n "$PORT" ] || PORT=8081
HOST=$(server_key "$STREAM_YAML" host)
case ${HOST:-} in ''|0.0.0.0|'::') HOST=127.0.0.1 ;; esac
setup_curl "$STREAM_YAML"

say ""
say "gt_tail_bench  $(now_utc)"
say "  model     $MODEL   (fleet $FLEET)"
say "  build     radiance $VER, git $GIT_SHA ($( [ "$GIT_DIRTY" = 0 ] && echo clean || echo "$GIT_DIRTY files dirty" )), binary sha256 $(first12 "$BIN_SHA")"
say "  cards     $(cards_line)"
say "  workload  $WARMUPS discarded + $RUNS measured generations, $MAXTOK tokens, temperature 0, seed $SEED, ignore_eos"
[ "$CHECKROW" = 1 ] && say "  KIND      CHECK row: a correctness gate (gpu-tail-check: on). The rate beside it is not a measurement"
say "  arms      streaming: no gpu-tail key      tail: $(tail_config_desc)"
[ "$DIAG_MODE" = 1 ] && say "  DIAGNOSTIC env: $DIAG_ENV  (a diagnostic row: armed is required, engagement is not, no delta)"
say "  files     $STREAM_YAML  sha256 $(sha12 "$STREAM_YAML")"
say "            $TAIL_YAML  sha256 $(sha12 "$TAIL_YAML")"
[ "$CHECKROW" = 0 ] && [ -n "$FLEET_CHECK" ] && [ "$FLEET_CHECK" != off ] && \
    warn "the fleet asks for gpu-tail-check: $FLEET_CHECK; the measured arm writes it off (with it on, the rank card also computes the tail's rows and the row is not a measurement). Use --check-row for the gate"
[ -z "$TAIL_MIB" ] && \
    warn "gpu-tail-budget-mib is not named, so the slab is 'as much as fits after the reserve' and the desktop's VRAM moves between runs"
[ -n "$TAIL_PROFILE" ] && [ ! -f "$TAIL_PROFILE" ] && \
    warn "gpu-tail-profile: $TAIL_PROFILE does not exist; the engine will refuse the mirror and the tail row will say so"

{
    echo "gt_tail_bench $(now_utc)"
    echo "model $MODEL"
    echo "fleet $FLEET sha256 $(sha256sum "$FLEET" | cut -d' ' -f1)"
    echo "streaming_yaml $STREAM_YAML sha256 $(sha256sum "$STREAM_YAML" | cut -d' ' -f1)"
    echo "tail_yaml $TAIL_YAML sha256 $(sha256sum "$TAIL_YAML" | cut -d' ' -f1)"
    echo "git $GIT_SHA dirty $GIT_DIRTY version $VER binary_sha256 $BIN_SHA"
    echo "warmups $WARMUPS runs $RUNS max_tokens $MAXTOK seed $SEED"
    echo "tail_dev $TAIL_DEV_SPEC budget_mib ${TAIL_MIB:-default} reserve_mib ${TAIL_RSV:-default} max ${TAIL_MAX:-default} profile ${TAIL_PROFILE:-none}"
} >> "$OUT/bench.log"

# ---- the engine's own reading of both files, before anything starts. --check loads no model and
# allocates nothing, so it is the cheapest way to find out that this build does not know the key.
chk_fail=0
case $ARMSEL in
    streaming) chk_files=$STREAM_YAML ;;
    tail)      chk_files=$TAIL_YAML ;;
    *)         chk_files="$STREAM_YAML $TAIL_YAML" ;;
esac
if [ "$NOCHECK" = 1 ]; then
    say "  --check  skipped (--no-check): an arm whose file the engine refuses will fail at that refusal"
else
    for f in $chk_files; do
        if ! "$BIN" --config "$f" --check > "$f.check" 2>&1; then
            chk_fail=1
            say ""
            say "  --check refused $f:"
            sed -n '1,6p' "$f.check" | sed 's/^/      /'
        fi
    done
fi

if [ "$DRYRUN" = 1 ]; then
    say ""
    say "---- $STREAM_YAML   (streaming: no gpu-tail key in '$MODEL')"
    sed 's/^/   /' "$STREAM_YAML"
    say ""
    say "---- $TAIL_YAML   (gpu tail)"
    sed 's/^/   /' "$TAIL_YAML"
    say ""
    say "---- the arms differ by"
    sed 's/^/   /' "$MDIR/arms.diff"
    say ""
    say "---- commands: one process an arm, this script's own child, SIGTERM on the way out"
    for arm in streaming tail; do
        case $arm in streaming) f=$STREAM_YAML ;; tail) f=$TAIL_YAML ;; esac
        say ""
        say "   env $(printf '%s' "$CLEAR" | tr '\n' ' ' | tr -s ' ') RADIANCE_LOG=info \\"
        say "       $BIN --config $f"
        say "       # then $WARMUPS discarded + $RUNS measured POST /v1/completions, $MAXTOK tokens, temperature 0, seed $SEED, ignore_eos;"
        say "       # then SIGTERM, wait, and read arm $arm's witnesses out of $MDIR/$arm/server.log"
    done
    say ""
    if [ "$chk_fail" = 1 ]; then
        say "   nothing was started, and the engine refuses one of the two files: a row whose file does"
        say "   not load cannot run its mechanism. If the refusal names gpu-tail, this build predates"
        say "   the YAML keys."
        exit 2
    fi
    say "   nothing was started (--dry-run)."
    exit 0
fi

if [ "$chk_fail" = 1 ]; then
    die "the engine refuses at least one of the two generated files (see above). If the refusal names gpu-tail, this build predates the YAML keys"
fi

# ============================================================================ the run

if [ -n "$(foreign_radiance)" ]; then
    die "a radiance is already running (pid $(foreign_radiance | tr '\n' ' ')); this rig is timed by one process at a time and this script signals only its own child"
fi

write_prompts
RA_TSV=$MDIR/rows.tsv
: > "$RA_TSV"

case $ARMSEL in
    streaming) run_arm streaming "$STREAM_YAML" ;;
    tail)      run_arm tail "$TAIL_YAML" ;;
    *)         run_arm streaming "$STREAM_YAML"; run_arm tail "$TAIL_YAML" ;;
esac

# The rig must be back before anything else starts, and a leaked 30 GiB context would poison a later
# run. Each arm asserts its own teardown; this is the same assertion across both.
snapshot_mem "$MDIR/last"
if [ -f "$MDIR/streaming/before" ]; then
    leak=$(vram_leak_of "$MDIR/streaming/before" "$MDIR/last")
    [ -z "$leak" ] || leak="the rig did not come back across the whole run: $leak"
    gap=$(ram_gap_of "$MDIR/streaming/before" "$MDIR/last")
    [ -z "$gap" ] || warn "advisory: host RAM $gap MiB below the start of the run (not a failure)"
    if [ -n "$leak" ]; then
        warn "$leak"
        [ "$RES_STREAM_OP" = ok ] && RES_STREAM_OP=failed
        [ "$RES_TAIL_OP" = ok ] && RES_TAIL_OP=failed
        RES_TAIL_WIT="${RES_TAIL_WIT:+$RES_TAIL_WIT; }a leak across the run: $leak"
    fi
fi

# ============================================================================ the two rows

say ""
say "== $MODEL"
say ""
printf '   %-10s %12s %10s %10s %16s\n' arm "tok/s mean" min max "vs streaming"
if [ "$RES_STREAM_OP" = ok ]; then
    printf '   %-10s %12s %10s %10s %16s\n' streaming "$RES_STREAM_DEC" "$RES_STREAM_LO" "$RES_STREAM_HI" "(baseline)"
elif [ "$RES_STREAM_OP" = skipped ]; then
    printf '   %-10s %12s %10s %10s %16s\n' streaming "not run" - - -
else
    printf '   %-10s %12s %10s %10s %16s\n' streaming FAILED - - -
fi
say "              witness: $RES_STREAM_WIT"
if [ "$RES_TAIL_OP" = ok ]; then
    d="-"
    if [ "$DIAG_MODE" = 1 ]; then d="(diagnostic)"
    elif [ "$CHECKROW" = 1 ]; then d="(check row)"
    elif [ "$RES_STREAM_OP" = ok ]; then d=$(delta_pct "$RES_TAIL_DEC" "$RES_STREAM_DEC"); fi
    printf '   %-10s %12s %10s %10s %16s\n' gpu-tail "$RES_TAIL_DEC" "$RES_TAIL_LO" "$RES_TAIL_HI" "$d"
elif [ "$RES_TAIL_OP" = skipped ]; then
    printf '   %-10s %12s %10s %10s %16s\n' gpu-tail "not run" - - -
else
    printf '   %-10s %12s %10s %10s %16s\n' gpu-tail FAILED - - -
fi
say "              witness: $RES_TAIL_WIT"
say ""

write_table "$MODEL"

case $ARMSEL in
    streaming) [ "$RES_STREAM_OP" = ok ] && exit 0 ;;
    tail)      [ "$RES_TAIL_OP" = ok ] && exit 0 ;;
    *)         [ "$RES_STREAM_OP" = ok ] && [ "$RES_TAIL_OP" = ok ] && exit 0 ;;
esac
say "at least one arm FAILED and prints no number: the reason is above and in its server.log under $MDIR"
exit 1
