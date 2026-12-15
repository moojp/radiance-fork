#!/usr/bin/env bash
# Shared CI driver for RadianceErnie55 `radmath` + `radisa` CPU-only verification.
# Invoked by `.github/workflows/radmath-ci.yml` AND runnable locally without a GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_RADIANCE_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"

STAGE="all"
RADIANCE_DIR="${RADIANCE_DIR:-${DEFAULT_RADIANCE_DIR}}"
SUITE_DIR="${RADMATH_SUITE_DIR:-}"
PYTHON_BIN="${RADMATH_PYTHON:-}"
CLANGXX="${RADISA_CXX:-}"
LLVM_MC="${RADISA_LLVM_MC:-}"
HIP_FILES_CSV=""
BASE_REF=""
OUT_DIR="${RADMATH_CI_OUT:-/tmp/radmath-ci-out}"
BUILD_DIR="${RADMATH_CI_BUILD_DIR:-}"
SUMMARY_MD=""
STRICT_RADISA=0
SKIP_IF_UNCHANGED=0

usage() {
  cat <<'EOF'
Usage: scripts/ci/run_radmath_ci.sh [options]

Options:
  --stage <1|2|3|all>       Stage to run (default: all)
                              1 = radmath Z3/source proofs + R9700 config priors
                              2 = radisa GFX1201 CPU assembly ISA gate + LightGBM SoL table + chain_scalar_audit
                              3 = CPU-only CMake/Ninja schema, arch, core & emu CTest gate
  --radiance-dir <dir>      Path to RadianceErnie55 checkout (default: repo root)
  --suite-dir <dir>         Path to radiance-rdna4-isa-suite checkout
  --python <bin>            Python 3.12 interpreter with z3, lightgbm, numpy, pyyaml
  --clangxx <bin>           ROCm clang++ binary for --cuda-device-only -S --offload-arch=gfx1201
  --llvm-mc <bin>           ROCm llvm-mc binary for radisa check
  --hip-files <f1,f2,...>   Comma-separated .hip paths for Stage 2 (default: auto-detect git diff or r4d_hca_mf.hip)
  --base-ref <ref>          Git base ref for changed-file detection in Stage 2
  --out-dir <dir>           Output directory for .s files, JSON & stage*_summary.md (default: /tmp/radmath-ci-out)
  --build-dir <dir>         CMake build directory for Stage 3 (default: <radiance-dir>/build-cpu-ci)
  --summary-md <file>       Optional extra Markdown file to append stage summaries into
  --strict                  Treat radisa warnings as errors in Stage 2
  --skip-if-unchanged       In Stage 2, exit 0 cleanly if no .hip/.h files changed vs --base-ref
  -h, --help                Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --stage) STAGE="$2"; shift 2 ;;
    --radiance-dir) RADIANCE_DIR="$2"; shift 2 ;;
    --suite-dir) SUITE_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --clangxx) CLANGXX="$2"; shift 2 ;;
    --llvm-mc) LLVM_MC="$2"; shift 2 ;;
    --hip-files) HIP_FILES_CSV="$2"; shift 2 ;;
    --base-ref) BASE_REF="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --summary-md) SUMMARY_MD="$2"; shift 2 ;;
    --strict) STRICT_RADISA=1; shift ;;
    --skip-if-unchanged) SKIP_IF_UNCHANGED=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 2 ;;
  esac
done

RADIANCE_DIR="$(cd "${RADIANCE_DIR}" && pwd)"
mkdir -p "${OUT_DIR}"
if [[ -z "${BUILD_DIR}" ]]; then
  BUILD_DIR="${RADIANCE_DIR}/build-cpu-ci"
fi

append_extra_summary() {
  local src_md="$1"
  if [[ -n "${SUMMARY_MD}" && -f "${src_md}" && "${SUMMARY_MD}" != "${src_md}" ]]; then
    mkdir -p "$(dirname "${SUMMARY_MD}")"
    cat "${src_md}" >> "${SUMMARY_MD}"
  fi
}

# Auto-discover radiance-rdna4-isa-suite (pure radisa)
resolve_suite_dir() {
  if [[ -n "${SUITE_DIR}" && -d "${SUITE_DIR}/radisa" ]]; then
    SUITE_DIR="$(cd "${SUITE_DIR}" && pwd)"
    return 0
  fi
  for cand in \
    "${RADIANCE_DIR}/../radiance-rdna4-isa-suite" \
    "${RADIANCE_DIR}/radiance-rdna4-isa-suite" \
    "/root/.gemini/antigravity-cli/scratch/radiance-rdna4-isa-suite"; do
    if [[ -d "${cand}/radisa" ]]; then
      SUITE_DIR="$(cd "${cand}" && pwd)"
      return 0
    fi
  done
  echo "ERROR: radiance-rdna4-isa-suite (radisa) not found. Pass --suite-dir or set RADMATH_SUITE_DIR." >&2
  exit 2
}

resolve_python() {
  if [[ -n "${PYTHON_BIN}" ]]; then
    return 0
  fi
  if [[ -n "${SUITE_DIR}" && -x "${SUITE_DIR}/.venv/bin/python" ]]; then
    PYTHON_BIN="${SUITE_DIR}/.venv/bin/python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
  else
    echo "ERROR: python3 not found." >&2
    exit 2
  fi
}

resolve_rocm_tools() {
  if [[ -z "${CLANGXX}" ]]; then
    for cand in \
      /opt/rocm/core-10.1/lib/llvm/bin/clang++ \
      /opt/rocm/lib/llvm/bin/clang++ \
      /opt/rocm/llvm/bin/clang++ \
      "$(command -v clang++ 2>/dev/null || true)"; do
      if [[ -n "${cand}" && -x "${cand}" ]]; then
        CLANGXX="${cand}"
        break
      fi
    done
  fi
  if [[ -z "${CLANGXX}" || ! -x "${CLANGXX}" ]]; then
    echo "ERROR: ROCm clang++ not found. Pass --clangxx or set RADISA_CXX." >&2
    exit 2
  fi
  if [[ -z "${LLVM_MC}" ]]; then
    local clang_dir
    clang_dir="$(dirname "${CLANGXX}")"
    for cand in \
      "${clang_dir}/llvm-mc" \
      /opt/rocm/core-10.1/lib/llvm/bin/llvm-mc \
      /opt/rocm/lib/llvm/bin/llvm-mc \
      /opt/rocm/llvm/bin/llvm-mc \
      "$(command -v llvm-mc 2>/dev/null || true)"; do
      if [[ -n "${cand}" && -x "${cand}" ]]; then
        LLVM_MC="${cand}"
        break
      fi
    done
  fi
}

run_stage_1() {
  resolve_suite_dir
  resolve_python
  echo "=== Stage 1: radmath Z3/source proofs + R9700 negative silicon priors ==="
  echo "  RADIANCE_DIR=${RADIANCE_DIR}"
  echo "  SUITE_DIR=${SUITE_DIR}"
  echo "  PYTHON=${PYTHON_BIN}"

  local stage1_md="${OUT_DIR}/stage1_summary.md"
  : > "${stage1_md}"

  local audit_json="${OUT_DIR}/radmath_libr4d_audit.json"
  local audit_rc=0
  PYTHONPATH="${SUITE_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    "${PYTHON_BIN}" -m radmath audit-libr4d --radiance-dir "${RADIANCE_DIR}" > "${audit_json}" || audit_rc=$?

  local parse_rc=0
  "${PYTHON_BIN}" - "${audit_json}" "${stage1_md}" <<'PY' || parse_rc=$?
import json, sys
from pathlib import Path

rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
summary_path = Path(sys.argv[2])
passed = rep.get("passed", 0)
total = rep.get("total", 0)
status = rep.get("status", "FAIL")
elapsed = rep.get("elapsed_ms", 0.0)
checks = rep.get("checks", [])
failed_checks = [c for c in checks if c.get("status") != "PROVED"]

print(f"[radmath-audit] status={status} passed={passed}/{total} elapsed_ms={elapsed}")
for c in checks:
    print(f"  - {c.get('name')}: {c.get('status')}")

icon = "✅" if (status == "PASS" and passed == total) else "❌"
lines = [
    f"### {icon} Stage 1: `radmath.libr4d_audit` Formal Z3 & Source Proofs",
    "",
    f"- **Result:** **{status}** (`{passed}/{total} PROVED` in `{elapsed} ms`)",
    "",
]
if failed_checks:
    lines.append("#### Failed Checks")
    for c in failed_checks:
        lines.append(f"- ❌ `{c.get('name')}` (`{c.get('status')}`)")
    lines.append("")

lines.append(f"<details><summary>All {total} formal checks ({passed}/{total} PROVED)</summary>")
lines.append("")
lines.append("| # | Check | Status |")
lines.append("| :---: | :--- | :---: |")
for idx, c in enumerate(checks, 1):
    st = c.get("status", "UNKNOWN")
    mark = "✅" if st == "PROVED" else "❌"
    lines.append(f"| {idx} | `{c.get('name')}` | {mark} **{st}** |")
lines.append("")
lines.append("</details>")
lines.append("")

summary_path.parent.mkdir(parents=True, exist_ok=True)
with summary_path.open("a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")

if status != "PASS" or passed != total:
    sys.exit(1)
PY

  # Audit configs/*.yaml against R9700 negative silicon priors
  local prior_rc=0
  "${PYTHON_BIN}" "${SCRIPT_DIR}/radisa_pr_report.py" audit-configs \
    --radiance-dir "${RADIANCE_DIR}" \
    --suite-dir "${SUITE_DIR}" \
    --summary-md "${stage1_md}" || prior_rc=$?

  # Verify tests/chain_scalar_audit.py syntax (full execution runs in Stage 2 with ROCm clang++)
  local chain_rc=0
  if [[ -f "${RADIANCE_DIR}/tests/chain_scalar_audit.py" ]]; then
    "${PYTHON_BIN}" -m py_compile "${RADIANCE_DIR}/tests/chain_scalar_audit.py" || chain_rc=$?
    if [[ ${chain_rc} -eq 0 ]]; then
      echo "[stage1] tests/chain_scalar_audit.py syntax OK"
    fi
    if [[ ${chain_rc} -eq 0 && -n "${HIP_BUILD_DIR:-}" && -f "${HIP_BUILD_DIR}/compile_commands.json" ]]; then
      "${PYTHON_BIN}" "${RADIANCE_DIR}/tests/chain_scalar_audit.py" \
        "${HIP_BUILD_DIR}" "${OUT_DIR}/chain_scalar_stage1" --check || chain_rc=$?
    fi
  fi

  append_extra_summary "${stage1_md}"

  if [[ ${audit_rc} -ne 0 || ${parse_rc} -ne 0 || ${prior_rc} -ne 0 || ${chain_rc} -ne 0 ]]; then
    return 1
  fi
}

discover_stage2_hip_files() {
  local -a files=()
  if [[ -n "${HIP_FILES_CSV}" ]]; then
    IFS=',' read -r -a raw_arr <<< "${HIP_FILES_CSV}"
    for f in "${raw_arr[@]}"; do
      [[ -z "${f}" ]] && continue
      if [[ "${f}" = /* ]]; then
        files+=("${f}")
      else
        files+=("${RADIANCE_DIR}/${f}")
      fi
    done
    printf '%s\n' "${files[@]}"
    return 0
  fi

  local diff_ref="${BASE_REF}"
  # Guard against all-zero SHAs emitted on new-branch push events
  if [[ "${diff_ref}" =~ ^0+$ ]]; then
    diff_ref=""
  fi
  if [[ -z "${diff_ref}" ]]; then
    if git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify origin/main >/dev/null 2>&1; then
      diff_ref="origin/main"
    elif git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify HEAD~1 >/dev/null 2>&1; then
      diff_ref="HEAD~1"
    fi
  fi

  local has_header_change=0
  if [[ -n "${diff_ref}" ]]; then
    while IFS= read -r rel; do
      [[ -z "${rel}" ]] && continue
      if [[ "${rel}" =~ ^(libr4d|libgeneric)/.*\.hip$ && -f "${RADIANCE_DIR}/${rel}" ]]; then
        files+=("${RADIANCE_DIR}/${rel}")
      elif [[ "${rel}" =~ ^(libr4d|libr4d_ernie55|libgeneric|kernelcommon|abi)/.*\.(h|hpp|cuh)$ ]]; then
        has_header_change=1
      fi
    done < <(git -c safe.directory='*' -C "${RADIANCE_DIR}" diff --name-only "${diff_ref}...HEAD")
  fi

  if [[ ${#files[@]} -eq 0 ]]; then
    if [[ ${has_header_change} -eq 1 || ${SKIP_IF_UNCHANGED} -eq 0 ]]; then
      # Representative ERNIE-5.5 smoke unit (chained + unchained kernels, VOPD-heavy)
      if [[ -f "${RADIANCE_DIR}/libr4d/r4d_hca_mf.hip" ]]; then
        files+=("${RADIANCE_DIR}/libr4d/r4d_hca_mf.hip")
      fi
    fi
  fi

  if [[ ${#files[@]} -gt 0 ]]; then
    printf '%s\n' "${files[@]}"
  fi
}

run_stage_2() {
  resolve_suite_dir
  resolve_python
  resolve_rocm_tools
  echo "=== Stage 2: radisa GFX1201 CPU ISA gate + LightGBM SoL report ==="
  echo "  CLANGXX=${CLANGXX}"
  echo "  LLVM_MC=${LLVM_MC:-<auto>}"

  local stage2_md="${OUT_DIR}/stage2_summary.md"
  : > "${stage2_md}"

  local -a hip_files=()
  while IFS= read -r f; do
    [[ -n "${f}" ]] && hip_files+=("${f}")
  done < <(discover_stage2_hip_files)

  if [[ ${#hip_files[@]} -eq 0 ]]; then
    echo "[stage2] No changed .hip/.h files to audit; skipping cleanly."
    cat > "${stage2_md}" <<'EOF'
### ⏭️ Stage 2: GFX1201 (`radisa`) Static ISA Gate & LightGBM SoL

- Skipped cleanly (no `.hip` / `.h` kernel files changed in this PR).

EOF
    append_extra_summary "${stage2_md}"
    return 0
  fi

  echo "[stage2] Auditing ${#hip_files[@]} HIP unit(s):"
  for f in "${hip_files[@]}"; do
    echo "  - ${f}"
  done

  local -a extra_args=()
  if [[ -n "${LLVM_MC}" ]]; then
    extra_args+=(--llvm-mc "${LLVM_MC}")
  fi
  if [[ ${STRICT_RADISA} -eq 1 ]]; then
    extra_args+=(--strict)
  fi
  local diff_ref="${BASE_REF}"
  if [[ "${diff_ref}" =~ ^0+$ ]]; then
    diff_ref=""
  fi
  if [[ -z "${diff_ref}" ]]; then
    if git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify origin/main >/dev/null 2>&1; then
      diff_ref="origin/main"
    elif git -c safe.directory='*' -C "${RADIANCE_DIR}" rev-parse --verify HEAD~1 >/dev/null 2>&1; then
      diff_ref="HEAD~1"
    fi
  fi
  if [[ -n "${diff_ref}" ]]; then
    extra_args+=(--base-ref "${diff_ref}")
  fi

  local cc_dir="${OUT_DIR}/stage2_cc"
  mkdir -p "${cc_dir}"
  local radisa_md="${OUT_DIR}/radisa_pr_report.md"
  : > "${radisa_md}"

  local isa_rc=0
  "${PYTHON_BIN}" "${SCRIPT_DIR}/radisa_pr_report.py" isa-gate \
    --radiance-dir "${RADIANCE_DIR}" \
    --suite-dir "${SUITE_DIR}" \
    --clangxx "${CLANGXX}" \
    --out-dir "${OUT_DIR}/isa" \
    --summary-md "${radisa_md}" \
    --write-compile-commands "${cc_dir}/compile_commands.json" \
    "${extra_args[@]}" \
    "${hip_files[@]}" || isa_rc=$?

  # Run upstream tests/chain_scalar_audit.py against the generated compile_commands.json
  local chain_rc=0
  local chain_out=""
  if [[ -f "${RADIANCE_DIR}/tests/chain_scalar_audit.py" && -f "${cc_dir}/compile_commands.json" ]]; then
    echo "[stage2] Running tests/chain_scalar_audit.py --check ..."
    chain_out="$("${PYTHON_BIN}" "${RADIANCE_DIR}/tests/chain_scalar_audit.py" \
      "${cc_dir}" "${OUT_DIR}/chain_scalar_s" --check 2>&1)" || chain_rc=$?
    echo "${chain_out}"
  fi

  # Assemble stage2_summary.md with collapsible <details> when >25 kernel rows
  "${PYTHON_BIN}" - "${radisa_md}" "${stage2_md}" "${isa_rc}" "${chain_rc}" "${chain_out}" <<'PY'
import sys
from pathlib import Path

radisa_md = Path(sys.argv[1])
stage2_md = Path(sys.argv[2])
isa_rc = int(sys.argv[3])
chain_rc = int(sys.argv[4])
chain_out = sys.argv[5].strip()

raw = radisa_md.read_text(encoding="utf-8") if radisa_md.is_file() else ""
lines = raw.splitlines()

# Identify markdown table lines to collapse if > 25 data rows
table_start = None
table_end = None
for idx, ln in enumerate(lines):
    if ln.startswith("| Unit | Kernel |"):
        table_start = idx
        break
if table_start is not None:
    table_end = table_start + 1
    while table_end < len(lines) and lines[table_end].startswith("|"):
        table_end += 1

data_rows = max(0, (table_end - table_start - 2)) if (table_start is not None and table_end is not None) else 0
out_lines = []
if table_start is not None and data_rows > 25:
    out_lines.extend(lines[:table_start])
    out_lines.append(f"<details><summary>Per-kernel GFX1201 radisa table ({data_rows} kernels)</summary>")
    out_lines.append("")
    out_lines.extend(lines[table_start:table_end])
    out_lines.append("")
    out_lines.append("</details>")
    out_lines.append("")
    out_lines.extend(lines[table_end:])
else:
    out_lines.extend(lines)

if chain_out:
    c_icon = "✅" if chain_rc == 0 else "❌"
    c_last = chain_out.splitlines()[-1]
    out_lines.append(f"- **Chain Scalar Audit (`tests/chain_scalar_audit.py --check`):** {c_icon} `{c_last}`")
    out_lines.append("")

stage2_md.write_text("\n".join(out_lines).rstrip() + "\n", encoding="utf-8")
PY

  append_extra_summary "${stage2_md}"

  if [[ ${isa_rc} -ne 0 || ${chain_rc} -ne 0 ]]; then
    return 1
  fi
}

run_stage_3() {
  echo "=== Stage 3: CPU-only CMake/Ninja schema, arch, core & emu tests ==="
  local stage3_md="${OUT_DIR}/stage3_summary.md"
  : > "${stage3_md}"

  cmake -S "${RADIANCE_DIR}" -B "${BUILD_DIR}" -G Ninja \
    -DRAD_WITH_HIP=OFF \
    -DRAD_BUILD_FULL_R4D=OFF \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo

  local -a desired_targets=(
    rad-schemas
    libref
    libavx
    glm
    spechub
    rad_suite_core
    rad_suite_server
    rad_suite_sched
    rad_suite_standalone
    ernie55_ffn_test
    ernie55_attn_test
    ernie55_dspark_test
    ernie55_test
    mem_test
  )

  local avail_targets
  avail_targets="$(ninja -C "${BUILD_DIR}" -t targets all | awk -F: '{print $1}')"
  local -a build_targets=()
  for t in "${desired_targets[@]}"; do
    if grep -qx "${t}" <<< "${avail_targets}"; then
      build_targets+=("${t}")
    else
      echo "[stage3] Note: optional target '${t}' not present in this build configuration."
    fi
  done

  if [[ ${#build_targets[@]} -eq 0 ]]; then
    echo "ERROR: No Stage 3 test targets found in ${BUILD_DIR}" >&2
    cat > "${stage3_md}" <<'EOF'
### ❌ Stage 3: CPU Schema, Arch & Core CTests

- **Result:** **FAIL** (no Stage 3 test targets found in CMake build)

EOF
    append_extra_summary "${stage3_md}"
    exit 1
  fi

  echo "[stage3] Building targets: ${build_targets[*]}"
  cmake --build "${BUILD_DIR}" --target "${build_targets[@]}" -j "$(nproc)"

  local ctest_regex="^(kernel_schema_sync|ops_doc|abi_layout_test|kernel_contract_test|r4d_ar2_coded_u4_test|ernie55_ffn_test|ernie55_attn_test|ernie55_dspark_test|ernie55_test|config_test|cvec_test|server_test|sched_test|mem_test)$"
  echo "[stage3] Running ctest -R '${ctest_regex}'"

  local ctest_log="${OUT_DIR}/stage3_ctest.log"
  local ctest_rc=0
  set +e
  ctest --test-dir "${BUILD_DIR}" --output-on-failure --no-tests=error -R "${ctest_regex}" 2>&1 | tee "${ctest_log}"
  ctest_rc="${PIPESTATUS[0]}"
  set -e

  python3 - "${ctest_log}" "${stage3_md}" "${ctest_rc}" <<'PY'
import re, sys
from pathlib import Path

log_text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
out_md = Path(sys.argv[2])
rc = int(sys.argv[3])

passed_tests = []
failed_tests = []
for ln in log_text.splitlines():
    m = re.search(r"Test\s+#\d+:\s+(\S+)\s+\.+\s+(Passed|\*\*\*Failed|\*\*\*Exception|\*\*\*Timeout)\s+([0-9.]+)\s+sec", ln)
    if m:
        name, state, sec = m.group(1), m.group(2), m.group(3)
        if state == "Passed":
            passed_tests.append((name, sec))
        else:
            failed_tests.append((name, state, sec))

total = len(passed_tests) + len(failed_tests)
m_time = re.search(r"Total Test time \(real\)\s*=\s*([0-9.]+)\s+sec", log_text)
total_sec = m_time.group(1) if m_time else "?"
icon = "✅" if (rc == 0 and not failed_tests and total > 0) else "❌"
status = "PASS" if (rc == 0 and not failed_tests and total > 0) else "FAIL"

lines = [
    f"### {icon} Stage 3: CPU Schema, Arch & Core CTests",
    "",
    f"- **Result:** **{status}** (`{len(passed_tests)}/{total}` passed in `{total_sec} s`)",
    "",
]
if failed_tests:
    lines.append("#### Failing Tests")
    for name, state, sec in failed_tests:
        lines.append(f"- ❌ `{name}` ({state}, {sec}s)")
    lines.append("")

if total > 0:
    lines.append(f"<details><summary>All {total} CPU CTests ({len(passed_tests)}/{total} passed)</summary>")
    lines.append("")
    lines.append("| Test | Status | Time |")
    lines.append("| :--- | :---: | :---: |")
    for name, sec in passed_tests:
        lines.append(f"| `{name}` | ✅ Passed | {sec}s |")
    for name, state, sec in failed_tests:
        lines.append(f"| `{name}` | ❌ {state} | {sec}s |")
    lines.append("")
    lines.append("</details>")
    lines.append("")

out_md.write_text("\n".join(lines), encoding="utf-8")
PY

  append_extra_summary "${stage3_md}"
  return "${ctest_rc}"
}

case "${STAGE}" in
  1)
    echo "[stage1] Retired in public CI (pure radisa + CPU CTests mode)."
    ;;
  2) run_stage_2 ;;
  3) run_stage_3 ;;
  all)
    run_stage_2
    run_stage_3
    ;;
  *)
    echo "ERROR: invalid --stage '${STAGE}' (expected 1, 2, 3, or all)" >&2
    exit 2
    ;;
esac
