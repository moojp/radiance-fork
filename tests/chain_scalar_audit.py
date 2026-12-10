#!/usr/bin/env python3
"""chain_scalar_audit.py BUILD_DIR OUT_DIR [--check] [--list] [--self-test]

A chained wait ends with an acquire: the agent-scope fence for the vector caches and, unless the
kernel's wait is the variant that leaves it out (`r4d_chain_wait_vec`), `s_dcache_inv` for the
scalar data cache (libr4d/r4d_chain.h). This audit compiles every HIP unit that holds a chained
(`r4dchain`) kernel to gfx1201 assembly with the build's own flags (compile_commands.json) and
checks two position-based rules. Both were re-derived after the record-coherence fix (12-10) made
a PRESENCE-based classification ("has any s_dcache_inv") vacuous: every chained kernel now
entry-flushes, so presence alone exempted kernels from every check and `--check` could no longer
fail. Position is what discriminates.

RULE 1 -- the record read (the load-bearing one). The chain record sits at RAD_CHAIN_KARG_OFF
(992, 0x3e0) of the launch's own kernarg slot; the ring hands that slot out again a lap later, and
a whole stale record passes the integrity check, so the record read that DECIDES whether to wait
must be preceded by an `s_dcache_inv` + `s_wait_kmcnt` pair (the compiler inserts no wait before
later scalar loads on its own). A kernel whose first record-region load has no such pair before it
is BAD. This is the rule the pre-fix artifact fails: its record loads are the kernel's first
instructions and its only invalidation sits behind the wait.

RULE 2 -- the vec form's operands (the pre-existing rule, unchanged in substance). A kernel with
NO `s_dcache_inv` anywhere may use the vec wait variant only when nothing it reads behind the
wait goes through a scalar load from a base other than the kernarg segment. Post-fix this
population is empty by construction (every chained kernel entry-flushes, and an entry flush also
makes later operand loads coherent), but the rule is kept: a future kernel that skips both the
entry flush and the acquire's invalidation is caught here.

UNITS: every .hip under libr4d, core/device, core/sched, libgeneric, libhalo, libr3d. The kernel
NAME filter is `r4dchain` and needs no widening: the mirror libs use `struct r4dchain` as the
chained template tag on purpose (gen_chain.h:2, halo_chain.h:25, r3dh_chain.h:25), so every
library's chained kernels already carry the marker in their mangled symbols.

gfx12 only, by this file's own convention: the audit compiles to gfx1201, and the fix's helper is
`#if defined(__GFX12__)`. On gfx10/gfx11 the helper is a no-op and the record read stays exposed
there -- the audit cannot see that, and neither can this file; it is a stated exposure, not a
covered one.

--self-test runs the classifier over recorded pre-fix / post-fix / exposed orderings and exits
non-zero if it cannot fail. It needs no build, so it is the fast gate: run it before trusting a
green --check.
--list also lists the kernels that pass, with their scalar-load counts.
--check exits 1 when a kernel breaks a rule. Without it the failures are listed, not fatal."""
import json, sys, os, re, shlex, subprocess, concurrent.futures as cf

RAD_CHAIN_KARG_OFF = 992  # abi/rad_abi.h; kernel args are statically asserted to end before it.


def sregs(t):
    """The scalar registers an operand names, [] for anything else (v, exec, vcc, an immediate)."""
    m = re.fullmatch(r"s\[(\d+):(\d+)\]", t)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    m = re.fullmatch(r"s(\d+)", t)
    return [int(m.group(1))] if m else []


def parse_off(t):
    t = t.strip()
    return int(t, 0) if re.fullmatch(r"0x[0-9a-fA-F]+|\d+", t) else None


def parse_kernel(lines):
    """One kernel's assembly lines -> a position-aware row. `lines` are the stripped instruction
    lines (comments/labels already dropped by the caller)."""
    cur = {"inv": 0, "dc": 0, "dc_acq": 0, "after": 0, "ex": [], "k": {0, 1},
           "rec_loads": 0, "rec_flushed": None,  # None = no record read seen yet
           "_dc": None, "_kmcnt": None, "_i": 0}
    for raw in lines:
        s = raw.strip()
        if not s or s.startswith((".", ";")):
            continue
        i = cur["_i"]; cur["_i"] += 1
        if s.startswith("global_inv") and ("SCOPE_DEV" in s or "SCOPE_SYS" in s):
            cur["inv"] += 1
        if s.startswith("s_dcache_inv"):
            cur["dc"] += 1
            if cur["inv"] > 0:
                cur["dc_acq"] += 1          # an invalidation after a fence belongs to the acquire
            cur["_dc"] = i; cur["_kmcnt"] = None
        if s.startswith("s_wait_kmcnt") and cur["_dc"] is not None:
            cur["_kmcnt"] = i
        ops = [o.strip() for o in s.split(None, 1)[1].split(",")] if " " in s else []
        op = s.split()[0]
        if op.startswith(("s_load_", "s_buffer_load_")) and len(ops) >= 2:
            base = None if op.startswith("s_buffer") else sregs(ops[1])
            karg_base = bool(base) and all(r in cur["k"] for r in base)
            # RULE 1: a record-region load (kernarg-derived base, offset >= 992).
            if karg_base and len(ops) >= 3:
                off = parse_off(ops[2])
                if off is not None and off >= RAD_CHAIN_KARG_OFF:
                    cur["rec_loads"] += 1
                    if cur["rec_flushed"] is None:   # the FIRST record read is the deciding one
                        cur["rec_flushed"] = (cur["_dc"] is not None and cur["_kmcnt"] is not None
                                              and cur["_dc"] < cur["_kmcnt"] < i)
            # RULE 2's counter: scalar loads from a non-kernarg base, behind the acquire fence.
            if cur["inv"] > 0 and not karg_base:
                cur["after"] += 1
                if len(cur["ex"]) < 2:
                    cur["ex"].append(s)
            for r in sregs(ops[0]):
                cur["k"].discard(r)
        elif ops and sregs(ops[0]) and not op.startswith(("s_cmp", "s_bitcmp", "s_wait", "s_cbranch")):
            d = sregs(ops[0])
            srcs = [sregs(o) for o in ops[1:]]
            src0 = srcs[0] if srcs else []
            derived = False
            if op in ("s_mov_b64", "s_mov_b32") and src0:
                derived = all(r in cur["k"] for r in src0)
            elif op in ("s_add_nc_u64", "s_add_u32", "s_add_co_u32", "s_add_nc_u32", "s_add_co_ci_u32", "s_addc_u32") and src0:
                derived = all(r in cur["k"] for r in src0)
            elif op == "s_cselect_b32" and src0:
                derived = all(r in cur["k"] for r in src0)
            if derived:
                cur["k"].update(d)
            else:
                for r in d:
                    cur["k"].discard(r)
    return cur


def classify(row):
    """-> (bad: bool, why: str). Both rules are evaluated independently and every violation is
    reported; neither is allowed to shadow the other. Rule 1 is the load-bearing check post-fix
    (every chained kernel entry-flushes, so rule 2's dc==0 gate is empty for them in practice);
    rule 2 is kept as the safety net for a kernel that reads no record and/or skips both the entry
    flush and the acquire's invalidation."""
    whys = []
    if row["rec_loads"] > 0 and not row["rec_flushed"]:
        whys.append("record read with no s_dcache_inv+s_wait_kmcnt before it")
    if row["dc"] == 0 and row["after"]:
        whys.append("no invalidation anywhere + %d operand scalar load(s) behind the acquire" % row["after"])
    if row["rec_loads"] == 0 and not whys:
        return False, "no record read"          # a chained kernel always reads it; not a coherence call
    return (bool(whys), "; ".join(whys) if whys else "ok")


def check_sfile(fn):
    """Group one assembly file's kernels by symbol, classify each chained (r4dchain) kernel.
    -> (n_chained, n_bad). Extracted so --self-test exercises the SAME grouping + filter + parse
    + classify pipeline the build-time run uses, not just the classifier in isolation."""
    nk = bad = 0
    kernels, cur_name, buf = [], None, None
    for line in open(fn, errors="replace"):
        m = re.match(r"^(_Z\S+):\s*; @", line)
        if m:
            if cur_name is not None:
                kernels.append((cur_name, buf))
            cur_name, buf = m.group(1), []
            continue
        if cur_name is not None:
            buf.append(line)
    if cur_name is not None:
        kernels.append((cur_name, buf))
    for name, buf in kernels:
        if "r4dchain" not in name:
            continue
        nk += 1
        row = parse_kernel(buf)
        is_bad, why = classify(row)
        if is_bad:
            bad += 1
            print("BAD  %-90s %s" % (name[:90], why))
        elif "--list" in sys.argv:
            print("ok   %-90s record loads %d, flushed %s, scalar loads behind acquire %d"
                  % (name[:90], row["rec_loads"], row["rec_flushed"], row["after"]))
    return nk, bad


def self_test():
    """Recorded orderings from the gfx1201 ISA receipts. The classifier MUST fail the broken ones
    and pass the fixed ones; a classifier that cannot fail is the thing this whole row exists to
    prevent, so this exits non-zero on any mismatch. No build needed."""
    F = []
    # PRE-FIX (the shipped artifact): record loads are the kernel's first instructions; the only
    # invalidation is the acquire's, 99 instructions later; operand loads ride behind it.
    F.append(("pre-fix (record read first, flush behind the wait)", [
        "s_load_b64 s[2:3], s[0:1], 0x3e0",       # record: deciding read, NO flush before it
        "s_load_b128 s[4:7], s[0:1], 0x3e8",
        "s_load_b64 s[2:3], s[0:1], 0x3f8",
        "s_load_b96 s[12:14], s[0:1], 0xf0",      # kernel args (< 992, not the record)
        "global_inv SCOPE_DEV",
        "s_dcache_inv", "s_wait_kmcnt 0x0",       # the acquire's invalidate, late
        "s_load_b256 s[20:27], s[0:1], 0xc0",
        "s_load_dword s[8], s[9], 0x1000",        # an operand load, non-kernarg base
    ], True))
    # POST-FIX (the fixed artifact): flush is the kernel's first instruction, record behind it.
    F.append(("post-fix (flush first, record behind it)", [
        "s_dcache_inv", "s_wait_kmcnt 0x0",       # entry flush: the kernel's first instructions
        "s_load_b64 s[2:3], s[0:1], 0x3e0",       # record, behind the flush
        "s_load_b128 s[4:7], s[0:1], 0x3e8",
        "s_load_b64 s[2:3], s[0:1], 0x3f8",
        "s_load_b96 s[12:14], s[0:1], 0xf0",
        "global_inv SCOPE_DEV",
        "s_dcache_inv", "s_wait_kmcnt 0x0",       # the acquire's own invalidate
        "s_load_dword s[8], s[9], 0x1000",        # operand load, coherent behind the acquire
        "s_dcache_inv", "s_wait_kmcnt 0x0",       # done()'s pre-read flush
        "s_load_b64 s[2:3], s[0:1], 0x3e0",       # done()'s record re-read
    ], False))
    # POST-FIX VEC FORM: entry flush present, no acquire invalidation (Scalar=false). Rule 1 passes;
    # rule 2 stays vacuous because dc>0. This is the case the entry flush also covers for operands.
    F.append(("post-fix vec form (entry flush, no acquire invalidation)", [
        "s_dcache_inv", "s_wait_kmcnt 0x0",
        "s_load_b64 s[2:3], s[0:1], 0x3e0",
        "global_inv SCOPE_DEV",                   # the fence; no scalar invalidation follows it
        "s_load_dword s[8], s[9], 0x1000",        # operand load -- coherent only because of the entry flush
    ], False))
    # POST-TRIM (entry flush only): the flush moved out of the reader to the top of the wait, so
    # done()'s record re-read carries NO flush of its own. Rule 1 still passes -- the FIRST record
    # load (in the wait) is behind the entry flush; done's re-read is not the first, and the atomic
    # after it is an L2 op, not a scalar-cache read. This is the layout the trim ships.
    F.append(("post-trim (entry flush, done re-read unflushed)", [
        "s_dcache_inv", "s_wait_kmcnt 0x0",       # entry flush: top of the wait
        "s_load_b64 s[2:3], s[0:1], 0x3e0",       # record, behind the entry flush (first record load)
        "global_inv SCOPE_DEV",                   # the acquire's fence
        "s_dcache_inv", "s_wait_kmcnt 0x0",       # the acquire's own invalidate
        "s_load_dword s[8], s[9], 0x1000",        # operand load, coherent behind the acquire
        "s_load_b64 s[2:3], s[0:1], 0x3e0",       # done()'s record re-read -- NO flush before it
    ], False))
    # EXPOSED (a future kernel that skips BOTH the entry flush and the acquire): rule 1 AND rule 2.
    F.append(("exposed (no invalidation anywhere, record + operands behind the fence)", [
        "s_load_b64 s[2:3], s[0:1], 0x3e0",
        "global_inv SCOPE_DEV",
        "s_load_dword s[8], s[9], 0x1000",
    ], True))
    bad = 0
    for name, lines, want_bad in F:
        row = parse_kernel(lines)
        got_bad, why = classify(row)
        ok = (got_bad == want_bad)
        print("%-58s %s  (%s)" % (name, "ok" if ok else "MISMATCH", why))
        if not ok:
            bad += 1
    # Full-pipeline fixture: a synthetic .s file with one non-chained kernel, one pre-fix chained
    # kernel and one post-fix chained kernel. check_sfile must count ONLY the two r4dchain kernels
    # and flag exactly the pre-fix one -- this exercises the grouping + name-filter path the
    # build-time run uses, not just the classifier in isolation.
    import tempfile
    synth = ("_Z9plainkernelv: ; @synth\n\ts_load_dword s[0], s[1], 0x10\n"
             "_Z13prefix_c6r4dchainEv: ; @synth\n"
             "\ts_load_b64 s[2:3], s[0:1], 0x3e0\n\tglobal_inv SCOPE_DEV\n"
             "\ts_dcache_inv\n\ts_wait_kmcnt 0x0\n"
             "_Z11postfix_c6r4dchainEv: ; @synth\n"
             "\ts_dcache_inv\n\ts_wait_kmcnt 0x0\n\ts_load_b64 s[2:3], s[0:1], 0x3e0\n")
    fd, synth_path = tempfile.mkstemp(suffix=".s"); os.close(fd)
    with open(synth_path, "w") as f:
        f.write(synth)
    try:
        p_nk, p_bad = check_sfile(synth_path)
        pipe_ok = (p_nk == 2 and p_bad == 1)
        print("%-58s %s  (chained=%d bad=%d, want chained=2 bad=1)"
              % ("pipeline (group + r4dchain filter + parse + classify)", "ok" if pipe_ok else "MISMATCH", p_nk, p_bad))
        if not pipe_ok:
            bad += 1
    finally:
        os.unlink(synth_path)
    print("self-test: %d fixture(s), %d mismatch(es)" % (len(F) + 1, bad))
    sys.exit(1 if bad else 0)


if "--self-test" in sys.argv:
    self_test()

args = [a for a in sys.argv[1:] if not a.startswith("--")]
bd, out = os.path.abspath(args[0]), os.path.abspath(args[1])
check = "--check" in sys.argv
os.makedirs(out, exist_ok=True)
cc = json.load(open(bd + "/compile_commands.json"))
units = [e for e in cc if e["file"].endswith(".hip") and
         any(d in e["file"] for d in ("/libr4d/", "/core/device/", "/core/sched/",
                                      "/libgeneric/", "/libhalo/", "/libr3d/"))]


def run(e):
    a = shlex.split(e["command"])
    o = []
    i = 0
    while i < len(a):
        if a[i] == "-o":
            i += 2; continue
        if a[i] == "-c":
            i += 1; continue
        if a[i].startswith("--offload-arch=") and a[i] != "--offload-arch=gfx1201":
            i += 1; continue
        if a[i] == "--no-offload-compress":
            i += 1; continue
        o.append(a[i]); i += 1
    s = out + "/" + os.path.basename(e["file"]) + ".s"
    o += shlex.split(os.environ.get("AUDIT_FLAGS", ""))
    if "--reuse" in sys.argv and os.path.exists(s):
        return s
    o = [x for x in o if x != e["file"]] + ["--offload-device-only", "-S", "-o", s, e["file"]]
    r = subprocess.run(o, cwd=e["directory"], capture_output=True, text=True)
    if r.returncode:
        print("FAIL", e["file"], r.stderr[-400:])
        return None
    return s


with cf.ThreadPoolExecutor(int(os.environ.get("J", "24"))) as ex:
    sfs = [s for s in ex.map(run, units) if s]
nk = bad = 0
for fn in sorted(sfs):
    f_nk, f_bad = check_sfile(fn)
    nk += f_nk
    bad += f_bad
print("chained kernels %d, breaking a rule %d" % (nk, bad))
if check and nk == 0:
    # An audit that checked nothing is not a pass. Zero chained kernels means the units filter,
    # the compile database, or the symbol-line format matched nothing -- fail loudly so a vacuous
    # run can never masquerade as green. This is also what makes the .s label-format question
    # (unverifiable from the host) self-resolving at the next build: a format mismatch shows up
    # here as a failure, not as a silent 0/0.
    print("FAIL: no chained kernels checked -- units filter, compile database, or symbol-line "
          "format matched nothing; treating as failure, not a pass")
    sys.exit(1)
sys.exit(1 if (check and bad) else 0)