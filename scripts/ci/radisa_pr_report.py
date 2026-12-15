#!/usr/bin/env python3
"""radisa_pr_report.py — CPU-only GFX1201 ISA hazard gate, occupancy/VOPD/spill
analyzer, LightGBM GreyBoxSiliconModel SoL estimator, and R9700 config prior audit.

Designed to be called by `scripts/ci/run_radmath_ci.sh` both locally and inside
GitHub Actions (writing a Markdown summary table to `$GITHUB_STEP_SUMMARY`).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _ensure_suite_on_path(suite_dir: Path) -> None:
    s = str(suite_dir.resolve())
    if s not in sys.path:
        sys.path.insert(0, s)


# ---------------------------------------------------------------------------
# Subcommand 1: audit-configs (R9700 negative silicon priors + YAML validation)
# ---------------------------------------------------------------------------

def _config_entry_to_prior_spec(model_name: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Map a Radiance `configs/*.yaml` model block to `audit_r9700_silicon_priors` keys."""
    kv_dtype = str(cfg.get("kv-cache-dtype", cfg.get("kv_cache_dtype", "bf16"))).lower()
    num_spec = int(cfg.get("num-speculative-tokens", cfg.get("num_speculative_tokens", 0)) or 0)
    draft_hybrid = str(cfg.get("draft-hybrid", cfg.get("draft_hybrid", "off"))).lower()
    is_ernie_hca = ("ernie" in model_name.lower()) or ("ernie" in str(cfg.get("model", "")).lower())
    has_dspark = is_ernie_hca and ((num_spec > 0) or (draft_hybrid in ("on", "true", "1", "yes")))
    # Unrotated HCA i8 KV degrades ERNIE DSpark acceptance unless explicit rotation is enabled
    hca_rotated = bool(cfg.get("hca-kv-rotated", cfg.get("hca_kv_rotated", False)))
    host_pages = str(cfg.get("host-pool-pages", cfg.get("host_pool_pages", ""))).lower()

    spec: Dict[str, Any] = {
        "kernel": model_name,
        "kv_cache_dtype": kv_dtype,
        "has_dspark_drafter": has_dspark,
        "hca_unrotated": (is_ernie_hca and kv_dtype == "i8" and not hca_rotated),
        "unrotated_hca_i8_kv": (is_ernie_hca and kv_dtype == "i8" and has_dspark and not hca_rotated),
        "host_pool_pages": host_pages,
        "madv_nohugepage": bool(cfg.get("madv-nohugepage", cfg.get("madv_nohugepage", False))),
        "microbatch_dual_trunk_split": bool(cfg.get("bevy-split", cfg.get("microbatch_dual_trunk_split", False))),
        "xp_next_unconditional": bool(cfg.get("xp-next-unconditional", cfg.get("xp_next_unconditional", False))),
        "radiance_ernie_xp": bool(cfg.get("radiance-ernie-xp", cfg.get("radiance_ernie_xp", False))),
        "uses_th_load_nt": bool(cfg.get("r4d-nt-weights", cfg.get("uses_th_load_nt", False))),
    }
    if "cold-expert-fraction" in cfg:
        spec["cold_expert_fraction"] = float(cfg["cold-expert-fraction"])
    return spec


def cmd_audit_configs(args: argparse.Namespace) -> int:
    print("[radisa-ci] audit-configs retired in public pure-radisa CI mode.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand 2: isa-gate (CPU clang++ -> GFX1201 .s -> radisa + VOPD + LightGBM)
# ---------------------------------------------------------------------------

def _shorten_kernel_name(mangled: str, max_len: int = 64) -> str:
    """Produce a readable short label for a C++/HIP mangled kernel symbol."""
    name = mangled
    if name.endswith(".kd"):
        name = name[:-3]
    if name.startswith("_Z"):
        # Strip anonymous namespace prefix (_ZN12_GLOBAL__N_1<len>) or _Z<len>
        m_anon = re.match(r"^_ZN12_GLOBAL__N_1(\d+)([A-Za-z_][A-Za-z0-9_]*)", name)
        m_plain = re.match(r"^_Z(\d+)([A-Za-z_][A-Za-z0-9_]*)", name)
        short = ""
        if m_anon:
            nlen = int(m_anon.group(1))
            short = m_anon.group(2)[:nlen]
        elif m_plain:
            nlen = int(m_plain.group(1))
            short = m_plain.group(2)[:nlen]
        if short:
            suffix = ""
            if "r4dchain" in name:
                suffix = " [chain]"
            elif "R4dUnchained" in name:
                suffix = " [unchained]"
            avail = max_len - len(suffix)
            if len(short) > avail:
                short = short[: max(1, avail - 3)] + "..."
            return short + suffix
    if len(name) > max_len:
        return name[: max_len - 3] + "..."
    return name


def _parse_asm_per_kernel_stats(asm_path: Path) -> Dict[str, Dict[str, Any]]:
    """Parse GFX1201 `.s` assembly to count VOPD (`v_dual_*`), WMMA, wait ops,
    and run the `r4dchain` scalar-load-behind-acquire check per kernel.
    """
    stats: Dict[str, Dict[str, Any]] = {}
    cur_name: Optional[str] = None
    cur: Optional[Dict[str, Any]] = None

    def _sregs(tok: str) -> List[int]:
        m = re.fullmatch(r"s\[(\d+):(\d+)\]", tok)
        if m:
            return list(range(int(m.group(1)), int(m.group(2)) + 1))
        m = re.fullmatch(r"s(\d+)", tok)
        return [int(m.group(1))] if m else []

    with asm_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m_lbl = re.match(r"^([A-Za-z0-9_.$]+):\s*;\s*@", line)
            if m_lbl:
                cur_name = m_lbl.group(1)
                cur = {
                    "total_inst": 0,
                    "vopd_count": 0,
                    "wmma_count": 0,
                    "wait_count": 0,
                    "global_inv_dev": 0,
                    "s_dcache_inv": 0,
                    "chain_bad_sload": 0,
                    "kregs": {0, 1},
                }
                stats[cur_name] = cur
                continue
            if cur is None:
                continue
            s = line.strip()
            if not s or s.startswith((".", ";")):
                continue
            op = s.split()[0]
            if op.endswith(":"):
                continue
            cur["total_inst"] += 1
            if op.startswith("v_dual_"):
                cur["vopd_count"] += 1
            elif op.startswith(("v_wmma_", "v_swmmac_")):
                cur["wmma_count"] += 1
            elif op.startswith("s_wait_"):
                cur["wait_count"] += 1

            # Track r4dchain acquire / s_dcache_inv scalar-load invariant
            if op == "global_inv" and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
                cur["global_inv_dev"] += 1
            if op == "s_dcache_inv":
                cur["s_dcache_inv"] += 1

            ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
            if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
                base = None if op.startswith("s_buffer") else _sregs(ops[1])
                if cur["global_inv_dev"] > 0 and not (base and all(r in cur["kregs"] for r in base)):
                    cur["chain_bad_sload"] += 1
                for r in _sregs(ops[0]):
                    cur["kregs"].discard(r)
            elif ops and _sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
                d = _sregs(ops[0])
                srcs = [_sregs(o) for o in ops[1:]]
                src0 = srcs[0] if srcs else []
                derived = False
                if op in ("s_mov_b64", "s_mov_b32", "s_add_nc_u64", "s_add_u32", "s_add_co_u32",
                          "s_add_nc_u32", "s_add_co_ci_u32", "s_addc_u32", "s_cselect_b32") and src0:
                    derived = all(r in cur["kregs"] for r in src0)
                if derived:
                    cur["kregs"].update(d)
                else:
                    for r in d:
                        cur["kregs"].discard(r)

    return stats


def _compile_hip_to_gfx1201_asm(
    hip_path: Path,
    out_asm: Path,
    clangxx: str,
    radiance_dir: Path,
    rocm_include: Optional[str],
    extra_flags: Sequence[str],
) -> Tuple[bool, str, List[str]]:
    cmd = [
        clangxx,
        "-x", "hip",
        "--cuda-device-only",
        "-S",
        "--offload-arch=gfx1201",
        "-mllvm", "-amdgpu-enable-vopd=true",
        "-std=c++17",
        "-O3",
        f"-I{radiance_dir / 'abi'}",
        f"-I{radiance_dir / 'libr4d'}",
        f"-I{radiance_dir / 'libgeneric'}",
        f"-I{radiance_dir / 'kernelcommon'}",
        f"-I{radiance_dir}",
    ]
    if rocm_include and Path(rocm_include).is_dir():
        cmd.append(f"-I{rocm_include}")
    cmd.extend(extra_flags)
    cmd.extend(["-o", str(out_asm), str(hip_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        return False, proc.stderr[-2000:], cmd
    return True, "", cmd


def _run_radisa_check(
    asm_path: Path,
    python_bin: str,
    suite_dir: Path,
    llvm_mc: Optional[str],
    strict: bool,
) -> Tuple[int, Dict[str, Any], str]:
    cmd = [python_bin, "-m", "radisa", "check", str(asm_path), "--format", "json"]
    if llvm_mc:
        cmd.extend(["--llvm-mc", llvm_mc])
    if strict:
        cmd.append("--strict")
    env = dict(os.environ)
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{suite_dir}:{prev_pp}" if prev_pp else str(suite_dir)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=300)
    try:
        report = json.loads(proc.stdout)
    except Exception:
        report = {
            "status": "PARSE_ERROR",
            "exit_code": proc.returncode,
            "counts": {"error": 1},
            "kernels": [],
            "findings": [{"severity": "error", "rule": "RADISA_PARSE", "message": proc.stderr[-800:]}],
        }
    return proc.returncode, report, proc.stderr


def _rdna4_waves_per_simd(vgprs: int) -> int:
    """Exact RDNA4 Wave32 dynamic-VGPR occupancy (`1536` VGPRs / SIMD32, 8-VGPR blocks, max 16 waves)."""
    clamped = max(1, min(256, int(vgprs)))
    alloc = ((clamped + 7) // 8) * 8
    return max(1, min(16, 1536 // alloc))


def _compute_wgs_per_cu(vgprs: int, lds_bytes: int, wg_threads: int) -> Tuple[int, int]:
    """Return `(waves_per_simd, wgs_per_cu)` on RDNA4 (gfx1201: 4 SIMDs/CU, 64 KiB LDS/CU)."""
    waves_per_simd = _rdna4_waves_per_simd(vgprs)
    waves_per_wg = max(1, (max(32, wg_threads) + 31) // 32)
    wgs_by_reg = max(1, (waves_per_simd * 4) // waves_per_wg)
    if lds_bytes > 0:
        wgs_by_lds = 65536 // lds_bytes
        return waves_per_simd, min(wgs_by_reg, wgs_by_lds)
    return waves_per_simd, wgs_by_reg


def _append_markdown(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(text)


def cmd_isa_gate(args: argparse.Namespace) -> int:
    suite_dir = Path(args.suite_dir).resolve()
    radiance_dir = Path(args.radiance_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _ensure_suite_on_path(suite_dir)

    hip_files = [Path(p).resolve() for p in args.hip_files]
    if not hip_files:
        print("[radisa-gate] No .hip files provided; nothing to check.")
        return 0

    allow_spill_substrings = [s for s in (args.allow_spill_kernels or "").split(",") if s.strip()]
    extra_flags = args.extra_flag or []

    # Discover ROCm include dir near clang++
    rocm_include = args.rocm_include
    if not rocm_include:
        clang_p = Path(args.clangxx).resolve()
        for cand in (
            clang_p.parent.parent.parent.parent / "include",
            clang_p.parent.parent.parent / "include",
            Path("/opt/rocm/include"),
        ):
            if (cand / "hip" / "hip_runtime.h").is_file():
                rocm_include = str(cand)
                break

    all_rows: List[Dict[str, Any]] = []
    compile_commands_entries: List[Dict[str, Any]] = []
    gate_failures: List[str] = []

    workers = max(1, min(args.jobs, len(hip_files)))

    def _audit_units(root_dir: Path, files: Sequence[Path], asm_out_dir: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Compile and run radisa on `files` under `root_dir`, returning (rows, failures, cc_entries, unit_results)."""
        rows: List[Dict[str, Any]] = []
        failures: List[Dict[str, Any]] = []
        cc_entries: List[Dict[str, Any]] = []

        def _proc(hip_path: Path) -> Dict[str, Any]:
            rel_unit = str(hip_path.relative_to(root_dir)) if hip_path.is_relative_to(root_dir) else hip_path.name
            asm_path = asm_out_dir / f"{hip_path.stem}.gfx1201.s"
            ok, err_msg, cmd_used = _compile_hip_to_gfx1201_asm(
                hip_path=hip_path,
                out_asm=asm_path,
                clangxx=args.clangxx,
                radiance_dir=root_dir,
                rocm_include=rocm_include,
                extra_flags=extra_flags,
            )
            if not ok:
                return {"unit": rel_unit, "hip_path": hip_path, "compile_ok": False, "error": err_msg, "cmd": cmd_used}
            asm_stats = _parse_asm_per_kernel_stats(asm_path)
            rc, radisa_rep, radisa_stderr = _run_radisa_check(
                asm_path=asm_path,
                python_bin=sys.executable,
                suite_dir=suite_dir,
                llvm_mc=args.llvm_mc,
                strict=args.strict,
            )
            return {
                "unit": rel_unit,
                "hip_path": hip_path,
                "asm_path": asm_path,
                "compile_ok": True,
                "cmd": cmd_used,
                "asm_stats": asm_stats,
                "radisa_rc": rc,
                "radisa_rep": radisa_rep,
                "radisa_stderr": radisa_stderr,
            }

        with cf.ThreadPoolExecutor(max_workers=max(1, min(workers, len(files)))) as ex:
            u_results = list(ex.map(_proc, files))

        for res in u_results:
            unit = res["unit"]
            if not res["compile_ok"]:
                failures.append({
                    "key": (unit, "", "compile"),
                    "unit": unit,
                    "msg": f"{unit}: clang++ gfx1201 compilation failed:\n{res['error']}",
                })
                continue

            cc_cmd = [x for x in res["cmd"] if x not in ("-S", "--cuda-device-only")]
            cc_clean: List[str] = []
            i = 0
            while i < len(cc_cmd):
                if cc_cmd[i] == "-o" and i + 1 < len(cc_cmd):
                    cc_clean.extend(["-c", "-o", str(asm_out_dir / f"{res['hip_path'].stem}.o")])
                    i += 2
                    continue
                cc_clean.append(cc_cmd[i])
                i += 1
            cc_entries.append({
                "directory": str(root_dir),
                "command": " ".join(cc_clean),
                "file": str(res["hip_path"]),
            })

            rep = res["radisa_rep"]
            asm_stats = res["asm_stats"]

            for gf in rep.get("findings", []):
                if gf.get("severity") in ("error", "incomplete"):
                    failures.append({
                        "key": (unit, "", f"top:{gf.get('rule')}"),
                        "unit": unit,
                        "msg": f"{unit}: radisa {gf.get('severity')} [{gf.get('rule')}]: {gf.get('message')}",
                    })

            for k in rep.get("kernels", []):
                kname = str(k.get("name", ""))
                meta = k.get("metadata", {}) or {}
                vgprs = int(meta.get(".vgpr_count", 0))
                sgprs = int(meta.get(".sgpr_count", 0))
                lds_b = int(meta.get(".group_segment_fixed_size", 0))
                priv_b = int(meta.get(".private_segment_fixed_size", 0))
                v_spills = int(meta.get(".vgpr_spill_count", 0))
                s_spills = int(meta.get(".sgpr_spill_count", 0))
                wg_thr = int(meta.get(".max_flat_workgroup_size", 256) or 256)

                waves_simd, wgs_cu = _compute_wgs_per_cu(vgprs, lds_b, wg_thr)

                st = asm_stats.get(kname, {})
                total_inst = max(1, int(k.get("instructions", st.get("total_inst", 1)) or 1))
                vopd_cnt = int(st.get("vopd_count", 0))
                wmma_cnt = int(st.get("wmma_count", 0))
                vopd_ratio = vopd_cnt / float(total_inst)

                k_findings = k.get("findings", []) or []
                err_rules = sorted({f.get("rule", "ERR") for f in k_findings if f.get("severity") in ("error", "incomplete")})
                warn_rules = sorted({f.get("rule", "WARN") for f in k_findings if f.get("severity") == "warning"})

                is_chain = "r4dchain" in kname
                chain_violation = bool(is_chain and st.get("s_dcache_inv", 0) == 0 and st.get("chain_bad_sload", 0) > 0)
                if chain_violation:
                    err_rules.append("CHAIN_SCALAR_LOAD_WITHOUT_DCACHE_INV")

                for er in err_rules:
                    failures.append({
                        "key": (unit, kname, f"hazard:{er}"),
                        "unit": unit,
                        "msg": f"{unit}::{_shorten_kernel_name(kname)}: ISA hazard(s): {er}",
                    })

                spill_findings = [f for f in k_findings if f.get("rule") == "REGISTER_SPILL"]
                if v_spills == 0:
                    # Pure SGPR-to-VGPR lane spills and local-array-only frames have 0 VGPR spills.
                    has_spill = False
                elif spill_findings and any("spill_analysis" in f for f in spill_findings):
                    has_spill = any(
                        not (f.get("spill_analysis") or {}).get("is_ok", False)
                        for f in spill_findings
                        if "spill_analysis" in f
                    )
                else:
                    has_spill = True
                spill_allowed = any(sub in kname for sub in allow_spill_substrings)
                if has_spill and args.fail_on_spill and not spill_allowed:
                    failures.append({
                        "key": (unit, kname, "spill"),
                        "unit": unit,
                        "msg": (
                            f"{unit}::{_shorten_kernel_name(kname)}: unexpected scratch spill "
                            f"(private={priv_b}B, vgpr_spills={v_spills}, sgpr_spills={s_spills})"
                        ),
                    })

                rows.append({
                    "unit": unit,
                    "kernel_full": kname,
                    "kernel_short": _shorten_kernel_name(kname),
                    "vgprs": vgprs,
                    "sgprs": sgprs,
                    "lds_bytes": lds_b,
                    "waves_per_simd": waves_simd,
                    "wgs_per_cu": wgs_cu,
                    "private_bytes": priv_b,
                    "vgpr_spills": v_spills,
                    "sgpr_spills": s_spills,
                    "vopd_count": vopd_cnt,
                    "vopd_pct": round(vopd_ratio * 100.0, 1),
                    "wmma_count": wmma_cnt,
                    "err_rules": err_rules,
                    "warn_rules": warn_rules,
                })
        return rows, failures, cc_entries, u_results

    all_rows, raw_failures, compile_commands_entries, _ = _audit_units(radiance_dir, hip_files, out_dir)

    pre_existing_failures: List[str] = []
    gate_failures: List[str] = []
    base_ref = (args.base_ref or "").strip()
    if raw_failures and base_ref and not re.fullmatch(r"0+", base_ref):
        rev_proc = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(radiance_dir), "rev-parse", "--verify", base_ref],
            capture_output=True, text=True,
        )
        if rev_proc.returncode == 0:
            import shutil
            import tempfile
            from collections import Counter

            failing_units = sorted({f["unit"] for f in raw_failures})
            tmp_wt_root = Path(tempfile.mkdtemp(prefix="radisa_base_"))
            tmp_wt = tmp_wt_root / "wt"
            base_out = tmp_wt_root / "out"
            base_out.mkdir(parents=True, exist_ok=True)
            base_counts: Counter = Counter()
            try:
                wt_add = subprocess.run(
                    ["git", "-c", "safe.directory=*", "-C", str(radiance_dir),
                     "worktree", "add", "--detach", str(tmp_wt), base_ref],
                    capture_output=True, text=True,
                )
                if wt_add.returncode == 0:
                    base_files = [tmp_wt / u for u in failing_units if (tmp_wt / u).is_file()]
                    if base_files:
                        _, base_failures, _, _ = _audit_units(tmp_wt, base_files, base_out)
                        base_counts = Counter(bf["key"] for bf in base_failures)
                else:
                    print(f"[radisa-gate] Note: could not check base_ref '{base_ref}': {wt_add.stderr.strip()}")
            finally:
                subprocess.run(
                    ["git", "-c", "safe.directory=*", "-C", str(radiance_dir),
                     "worktree", "remove", "--force", str(tmp_wt)],
                    capture_output=True, text=True,
                )
                shutil.rmtree(tmp_wt_root, ignore_errors=True)

            seen_counts: Counter = Counter()
            for f in raw_failures:
                key = f["key"]
                seen_counts[key] += 1
                if base_counts.get(key, 0) >= seen_counts[key]:
                    pre_existing_failures.append(f["msg"])
                else:
                    gate_failures.append(f["msg"])
        else:
            gate_failures = [f["msg"] for f in raw_failures]
    else:
        gate_failures = [f["msg"] for f in raw_failures]

    # Write compile_commands.json for optional chain_scalar_audit.py invocation
    if args.write_compile_commands and compile_commands_entries:
        cc_path = Path(args.write_compile_commands)
        cc_path.parent.mkdir(parents=True, exist_ok=True)
        cc_path.write_text(json.dumps(compile_commands_entries, indent=2) + "\n", encoding="utf-8")

    # Write JSON report
    report_json = {
        "schema": "radisa-pr-gate/2",
        "status": "FAIL" if gate_failures else "PASS",
        "units_checked": len(hip_files),
        "kernels_checked": len(all_rows),
        "failures": gate_failures,
        "pre_existing_failures": pre_existing_failures,
        "kernels": all_rows,
    }
    (out_dir / "radisa_pr_report.json").write_text(json.dumps(report_json, indent=2) + "\n", encoding="utf-8")

    # Build Markdown summary table
    md_lines = [
        "### GFX1201 (`radisa`) Static ISA Gate",
        "",
        f"- **Units compiled on CPU (`--offload-arch=gfx1201`):** {len(hip_files)}",
        f"- **Kernels audited:** {len(all_rows)}",
        f"- **Gate Verdict:** **{'FAIL' if gate_failures else 'PASS'}** ({len(gate_failures)} failure(s))",
        "",
        "| Unit | Kernel | VGPR | SGPR | LDS (B) | Waves/SIMD | WGs/CU | Spills (B/V/S) | VOPD (`v_dual_*`) | WMMA | `radisa` Hazards |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in all_rows:
        spills_str = f"{r['private_bytes']}B / {r['vgpr_spills']} / {r['sgpr_spills']}"
        vopd_str = f"{r['vopd_count']} ({r['vopd_pct']}%)"
        if r["err_rules"]:
            haz_str = "FAIL: " + ", ".join(r["err_rules"])
        elif r["warn_rules"]:
            haz_str = "WARN: " + ", ".join(r["warn_rules"])
        else:
            haz_str = "PASS (0)"
        md_lines.append(
            f"| `{r['unit']}` | `{r['kernel_short']}` | {r['vgprs']} | {r['sgprs']} | {r['lds_bytes']} | "
            f"{r['waves_per_simd']} | {r['wgs_per_cu']} | {spills_str} | {vopd_str} | {r['wmma_count']} | {haz_str} |"
        )
    md_lines.append("")
    if pre_existing_failures:
        md_lines.append(f"#### Pre-existing Findings on `{base_ref}` ({len(pre_existing_failures)}, non-blocking)")
        for pf in pre_existing_failures[:25]:
            md_lines.append(f"- {pf}")
        if len(pre_existing_failures) > 25:
            md_lines.append(f"- ... ({len(pre_existing_failures) - 25} more)")
        md_lines.append("")
    if gate_failures:
        md_lines.append("#### Failures")
        for gf in gate_failures:
            md_lines.append(f"- {gf}")
        md_lines.append("")

    md_text = "\n".join(md_lines) + "\n"
    if args.summary_md:
        _append_markdown(Path(args.summary_md), md_text)

    print(md_text)
    return 1 if gate_failures else 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="radmath + radisa CPU CI report & gate tool")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_cfg = sub.add_parser("audit-configs", help="Audit configs/*.yaml against R9700 negative silicon priors")
    p_cfg.add_argument("--radiance-dir", required=True)
    p_cfg.add_argument("--suite-dir", required=True)
    p_cfg.add_argument("--summary-md", default="")

    p_isa = sub.add_parser("isa-gate", help="Compile .hip to gfx1201 .s on CPU, run radisa + LightGBM SoL report")
    p_isa.add_argument("--radiance-dir", required=True)
    p_isa.add_argument("--suite-dir", required=True)
    p_isa.add_argument("--clangxx", required=True)
    p_isa.add_argument("--llvm-mc", default="")
    p_isa.add_argument("--rocm-include", default="")
    p_isa.add_argument("--out-dir", required=True)
    p_isa.add_argument("--summary-md", default="")
    p_isa.add_argument("--write-compile-commands", default="")
    p_isa.add_argument("--max-spill-bytes", type=int, default=0)
    p_isa.add_argument("--fail-on-spill", action="store_true", default=True)
    p_isa.add_argument("--no-fail-on-spill", dest="fail_on_spill", action="store_false")
    p_isa.add_argument("--allow-spill-kernels", default="")
    p_isa.add_argument("--strict", action="store_true", default=False)
    p_isa.add_argument("--jobs", type=int, default=4)
    p_isa.add_argument("--extra-flag", action="append", default=[])
    p_isa.add_argument("--base-ref", default="")
    p_isa.add_argument("hip_files", nargs="*")

    args = ap.parse_args(argv)
    if args.cmd == "audit-configs":
        return cmd_audit_configs(args)
    if args.cmd == "isa-gate":
        return cmd_isa_gate(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
