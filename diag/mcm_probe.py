#!/usr/bin/env python3
"""
mcm_probe.py -- mid-circuit measurement probe for an IBM backend.
=================================================================
A surface-code d=3 job on ibm_yonsei returned outcomes that are correct
up to the first mid-circuit measurement and uniformly random after it,
while the same ISA circuit is exact in noiseless Aer.  This script
builds a small probe job on the same physical qubits that checks
whether a mid-circuit measurement preserves the state, whether the
measured qubit can be reused by later gates and measurements, and
whether the neighbouring data qubit is disturbed.

subcommands
  selftest  build, transpile and check every probe on noiseless Aer
  submit    transpile for each DD variant and submit all PUBs as one job
  analyze   read the job (or a noiseless replay) and write summary.csv

No reset is used anywhere: an ancilla that is measured mid-circuit is
measured again later, which is exactly the condition under test.

Two suites.  "base" is the probe above.  "delay" repeats the base tests
with an idle delay inserted after every mid-circuit measurement, and adds
controls that replace the measurement by an idle of the same duration, so
an effect that fades with the delay can be told apart from plain idling.

Run against another checkout with
  python /some/where/mcm_probe.py --repo ~/KCS2027 selftest ...
"""
import argparse
import csv
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ClassicalRegister

TESTS = ("mm0", "mm1", "mxm", "m5", "hmm", "cx_after", "noreset3",
         "spectator")
EXPECTED = {"mm0": (0, 0), "mm1": (1, 1), "mxm": (1, 0),
            "m5": (1, 1, 1, 1, 1), "hmm": "equal",
            "cx_after": (0, 1, 1), "noreset3": (1, 0, 1, 1),
            "spectator": (0, 0),
            "idle5": (1,), "xidlex": (0,),
            "spectator_idle": (0, 0), "cx_idle": (1, 1)}
PAIR_TESTS = ("cx_after", "noreset3", "spectator")
# Delay suite: the base tests that take a delay, and the idling controls
# (the mid-circuit measurement replaced by idle of the measurement time).
DELAY_TESTS = ("m5", "mxm", "spectator", "cx_after")
CONTROL_TESTS = ("idle5", "xidlex", "spectator_idle", "cx_idle")
CONTROL_PAIR_TESTS = ("spectator_idle", "cx_idle")

# One program per test: a list of rounds, a round being the ops that every
# unit executes in parallel.  Roles are "q" for a single qubit, "a" for the
# ancilla role and "d" for the data role of a pair (a = smaller physical
# index).  ("cx", "d", "a") is CX(d->a), emitted as H(a) CZ(a,d) H(a).
_PROGRAMS = {
    "mm0": [[("m", "q")],
            [("m", "q")]],
    "mm1": [[("x", "q")],
            [("m", "q")], [("m", "q")]],
    "mxm": [[("x", "q")],
            [("m", "q")], [("x", "q")], [("m", "q")]],
    "m5": [[("x", "q")]] + [[("m", "q")]] * 5,
    "hmm": [[("h", "q")],
            [("m", "q")], [("m", "q")]],
    "cx_after": [[("x", "d")],
                 [("m", "a")], [("cx", "d", "a")], [("m", "a")],
                 [("m", "d")]],
    "noreset3": ([[("x", "d")]]
                 + [[("cx", "d", "a")], [("m", "a")]] * 3
                 + [[("m", "d")]]),
    "spectator": [[("h", "d")],
                  [("m", "a")], [("h", "d")], [("m", "d")]],
}

_REPO = Path(__file__).resolve().parents[1]


def use_repo(path=None):
    """Put the checkout root first on sys.path so the repo helpers import.

    Idempotent; called from main() and from every function that needs a
    repo helper, so the module also works when imported directly."""
    global _REPO
    if path is not None:
        _REPO = Path(path).expanduser().resolve()
    root = str(_REPO)
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    return _REPO


@dataclass
class Probe:
    """One circuit: a test run in parallel on a set of disjoint units."""
    name: str
    test: str
    circuit: QuantumCircuit
    units: list          # unit -> tuple of physical qubits
    clbits: list         # unit -> clbit indices, in the table's bit order
    expected: object     # EXPECTED[test]
    delay_us: object = None   # delay after each mid-circuit measurement


def pairs_from_coupling(qubits, coupling_edges):
    """Undirected coupling edges with both ends in `qubits` as (min, max)."""
    qs = set(qubits)
    return sorted({(min(a, b), max(a, b)) for a, b in coupling_edges
                   if a in qs and b in qs})


def matchings(pairs):
    """Greedy partition of pairs into matchings (sorted order, first fit)."""
    groups, used = [], []
    for a, b in sorted(pairs):
        for g, taken in zip(groups, used):
            if a not in taken and b not in taken:
                g.append((a, b))
                taken.update((a, b))
                break
        else:
            groups.append([(a, b)])
            used.append({a, b})
    return groups


def _build_probe(name, test, qubits, index, units, program=None,
                 delay_us=None, dt=None):
    """Circuit of one probe: every unit runs the test program in lockstep.

    A barrier over all qubits between rounds keeps the transpiler from
    reordering or merging the steps.  A ("delay", seconds) op idles every
    qubit of the unit for that time, emitted in dt samples."""
    if program is None:
        program = _PROGRAMS[test]
    nb = 2 if EXPECTED[test] == "equal" else len(EXPECTED[test])
    qc = QuantumCircuit(len(qubits))
    creg = ClassicalRegister(nb * len(units), "c")
    qc.add_register(creg)
    clbits = [list(range(i * nb, (i + 1) * nb)) for i in range(len(units))]
    taken = [0] * len(units)                  # measurements emitted per unit
    for r, step in enumerate(program):
        for ui, unit in enumerate(units):
            roles = {"a": 0, "d": 1} if len(unit) == 2 else {"q": 0}
            for op in step:
                kind = op[0]
                if kind == "m":
                    qc.measure(index[unit[roles[op[1]]]],
                               creg[clbits[ui][taken[ui]]])
                    taken[ui] += 1
                elif kind == "x":
                    qc.x(index[unit[roles[op[1]]]])
                elif kind == "h":
                    qc.h(index[unit[roles[op[1]]]])
                elif kind == "cx":
                    # CX(d->a) as H(a) CZ(a,d) H(a): the device's 2q basis
                    ctrl = index[unit[roles[op[1]]]]     # d
                    targ = index[unit[roles[op[2]]]]     # a
                    qc.h(targ)
                    qc.cz(ctrl, targ)
                    qc.h(targ)
                elif kind == "delay":
                    if dt is None:
                        raise ValueError("a delay op needs dt")
                    n = round(op[1] / dt)            # dt samples (integer)
                    for q in unit:
                        qc.delay(n, index[q], unit="dt")
                else:
                    raise ValueError(f"unknown op {kind}")
        if r != len(program) - 1:
            qc.barrier()
    return Probe(name=name, test=test, circuit=qc,
                 units=[tuple(u) for u in units], clbits=clbits,
                 expected=EXPECTED[test], delay_us=delay_us)


def _insert_delay_rounds(program, seconds):
    """A delay round after every measurement round followed by a round."""
    out = []
    for r, step in enumerate(program):
        out.append(step)
        if r != len(program) - 1 and any(op[0] == "m" for op in step):
            out.append([("delay", seconds)])
    return out


def _control_programs(meas_us):
    """Programs that idle for the measurement time instead of measuring."""
    delay = [("delay", meas_us * 1e-6)]
    return {
        "idle5": [[("x", "q")]] + [delay] * 4 + [[("m", "q")]],
        "xidlex": [[("x", "q")], delay, [("x", "q")], [("m", "q")]],
        "spectator_idle": [[("h", "d")], delay, [("h", "d")],
                           [("m", "a")], [("m", "d")]],
        "cx_idle": [[("x", "d")], delay, [("cx", "d", "a")],
                    [("m", "a")], [("m", "d")]],
    }


def _append_test(probes, test, qubits, index, pairs, program, name=None,
                 delay_us=None, dt=None, pair=None):
    """Append a test's probes: singles on every qubit, pairs per matching."""
    name = test if name is None else name
    if pair is None:
        pair = test in PAIR_TESTS
    if pair:
        for k, group in enumerate(matchings(pairs)):
            probes.append(_build_probe(f"{name}_{k}", test, qubits, index,
                                       group, program, delay_us, dt))
    else:
        probes.append(_build_probe(name, test, qubits, index,
                                   [(q,) for q in qubits], program,
                                   delay_us, dt))


def build_probes(qubits, pairs, suite="base", delays_us=(0, 0.5, 1, 2, 4),
                 meas_us=1.78, dt=None):
    """All probes of one suite.

    "base": the base tests, single-qubit tests run on every qubit at once
    and pair tests one probe per matching (the extra arguments are
    ignored).  "delay": part A repeats DELAY_TESTS with a delay round
    inserted after every mid-circuit measurement that is followed by
    another round (D=0 inserts nothing, so the circuit equals the base
    one); part B adds the idling controls, which need dt and meas_us."""
    qubits = list(qubits)
    index = {q: i for i, q in enumerate(qubits)}
    probes = []
    if suite == "base":
        for test in TESTS:
            _append_test(probes, test, qubits, index, pairs, _PROGRAMS[test])
        return probes
    if suite != "delay":
        raise ValueError(f"unknown suite {suite!r}")
    if dt is None:
        raise ValueError("suite 'delay' needs dt (seconds per dt sample)")
    for D in delays_us:
        seconds = float(D) * 1e-6
        for test in DELAY_TESTS:
            program = _PROGRAMS[test]
            if seconds:
                program = _insert_delay_rounds(program, seconds)
            _append_test(probes, test, qubits, index, pairs, program,
                         name=f"{test}_d{float(D):g}", delay_us=float(D),
                         dt=dt)
    programs = _control_programs(meas_us)
    for test in CONTROL_TESTS:
        _append_test(probes, test, qubits, index, pairs, programs[test],
                     dt=dt, pair=test in CONTROL_PAIR_TESTS)
    return probes


def _check_layout(tqc, probe):
    """Refuse a transpiled circuit that routed or left the probe's units."""
    units = {tuple(sorted(u)) for u in probe.units if len(u) == 2}
    for inst in tqc.data:
        if inst.operation.name == "swap":
            raise RuntimeError(f"{probe.name}: transpiled circuit has a swap")
        if len(inst.qubits) == 2:
            pair = tuple(sorted(tqc.find_bit(q).index for q in inst.qubits))
            if pair not in units:
                raise RuntimeError(
                    f"{probe.name}: 2q gate {inst.operation.name} on {pair} "
                    f"is not one of the probe's units")


def transpile_probes(probes, backend, qubits, dd=None):
    """Transpile every probe onto the device qubits (fixed initial layout),
    then insert DD when `dd` is given."""
    from qiskit import transpile
    tqcs = []
    for probe in probes:
        tqc = transpile(probe.circuit, backend=backend,
                        initial_layout=list(qubits), optimization_level=1)
        if dd is not None:
            use_repo()
            from circuits.heavyhex.dd_utils import apply_dd
            tqc = apply_dd(tqc, backend.target, sequence=dd)
        _check_layout(tqc, probe)
        tqcs.append(tqc)
    return tqcs


def evaluate(probes, bit_arrays, label=""):
    """One row per (probe, unit).

    bit_arrays[i] is a (shots, n_clbits) uint8 array for probe i in clbit
    order (to_bool_array(order="little"))."""
    rows = []
    for probe, arr in zip(probes, bit_arrays):
        arr = np.asarray(arr, dtype=np.uint8)
        for unit, cl in zip(probe.units, probe.clbits):
            sub = arr[:, list(cl)]
            if probe.expected == "equal":
                ok = np.all(sub == sub[:, :1], axis=1)
            else:
                ok = np.all(sub == np.asarray(probe.expected, dtype=np.uint8),
                            axis=1)
            rows.append({
                "label": label,
                "test": probe.test,
                "probe": probe.name,
                "unit": "-".join(str(q) for q in unit),
                "shots": int(sub.shape[0]),
                "success_rate": float(ok.mean()),
                "one_rates": [float(sub[:, j].mean())
                              for j in range(sub.shape[1])],
                "delay_us": probe.delay_us,
            })
    return rows


# ------------------------------------------------------------------ helpers
def _load_contract(layout_path, coupling_path=None):
    """job.json + coupling.json -> (qubits, edges, pairs, num_qubits)."""
    layout_path = Path(layout_path)
    layout = json.load(open(layout_path))
    qubits = [int(q) for q in layout["initial_layout"]]
    if coupling_path is None:
        coupling_path = layout_path.parent / "coupling.json"
    cm = json.load(open(coupling_path))
    edges = cm["coupling_map"]
    pairs = pairs_from_coupling(qubits, edges)
    return qubits, edges, pairs, int(cm["num_qubits"])


def _aer_sampler():
    """Noiseless stabilizer sampler (shared by selftest and analyze).

    The seed goes to the sampler's `seed` argument: qiskit-aer 0.17 raises
    "multiple values for keyword argument 'seed_simulator'" when it is
    passed through run_options while `seed` is None."""
    from qiskit_aer.primitives import SamplerV2
    return SamplerV2(seed=7,
                     options={"backend_options": {"method": "stabilizer"}})


def _bit_arrays(result):
    return [pub.data["c"].to_bool_array(order="little").astype(np.uint8)
            for pub in result]


def _table(rows, title=""):
    """Per (dd, test) min/median/mean of success_rate over the units."""
    if title:
        print(title)
    print(f"{'dd':<6}{'test':<12}{'units':>6}{'min':>8}{'median':>9}"
          f"{'mean':>9}")
    for label in dict.fromkeys(r["label"] for r in rows):
        for test in TESTS:
            s = [r["success_rate"] for r in rows
                 if r["label"] == label and r["test"] == test]
            if not s:
                continue
            print(f"{label:<6}{test:<12}{len(s):>6}{min(s):>8.3f}"
                  f"{statistics.median(s):>9.3f}{statistics.mean(s):>9.3f}")


def _delay_table(rows, title=""):
    """Per (dd, test, delay_us) means over the units, bit by bit.

    The one-rate of each bit is the mean over the units of the fraction of
    shots where that clbit read 1, so the m5 decay against the delay shows
    directly (bit j is measurement j of the unit)."""
    if title:
        print(title)
    print(f"{'dd':<6}{'test':<16}{'delay_us':>9}{'units':>6}{'success':>9}"
          f"  one_rates (mean over units)")
    groups = {}
    for r in rows:
        key = (r["label"], r["test"], r["delay_us"])
        groups.setdefault(key, []).append(r)
    for (label, test, delay), rs in groups.items():
        ones = np.mean([r["one_rates"] for r in rs], axis=0)
        d = "-" if delay is None else f"{delay:g}"
        print(f"{label:<6}{test:<16}{d:>9}{len(rs):>6}"
              f"{statistics.mean([r['success_rate'] for r in rs]):>9.3f}"
              f"  " + ",".join(f"{v:.3f}" for v in ones))


def _parse_delays(text):
    """--delays-us '0,0.5,1' -> (0.0, 0.5, 1.0)."""
    return tuple(float(v) for v in text.split(",") if v.strip())


def _median_measure_us(target, qubits):
    """Median `measure` duration over the layout qubits, in microseconds.

    Target durations are in seconds; the median is taken over the qubits
    the probes actually use, so one slow qubit does not set the value."""
    if "measure" not in target.operation_names:
        raise SystemExit("backend.target has no 'measure' instruction")
    props = target["measure"]
    durs = [props[(q,)].duration for q in qubits
            if (q,) in props and props[(q,)].duration is not None]
    if not durs:
        raise SystemExit("backend.target has no measure duration for the "
                         "layout qubits - pass --meas-us")
    return statistics.median(durs) * 1e6


def _dd_name(dd):
    return "none" if dd is None else dd


# --------------------------------------------------------------- subcommands
def selftest(args):
    """Build, transpile and replay every probe on noiseless Aer."""
    from qiskit.providers.fake_provider import GenericBackendV2

    qubits, edges, pairs, num_qubits = _load_contract(args.layout_json,
                                                      args.coupling)
    backend = GenericBackendV2(num_qubits,
                               basis_gates=["cz", "id", "rz", "sx", "x"],
                               coupling_map=edges, seed=1)
    if args.suite == "delay":
        if backend.dt is None:
            sys.exit("GenericBackendV2 has no dt - cannot build the "
                     "delay suite")
        probes = build_probes(qubits, pairs, suite="delay", dt=backend.dt)
        variants = (None,)        # DD would fill the inserted delays
    else:
        probes = build_probes(qubits, pairs)
        variants = (None, "XX4")
    sim = _aer_sampler()
    print(f"{len(qubits)} qubits, {len(pairs)} coupling pairs, "
          f"{len(probes)} probes, suite {args.suite}")

    rows = []
    for dd in variants:
        tqcs = transpile_probes(probes, backend, qubits, dd)
        bits = _bit_arrays(sim.run(tqcs, shots=args.shots).result())
        rows += evaluate(probes, bits, label=_dd_name(dd))
    title = f"noiseless selftest ({args.shots} shots per probe)"
    if args.suite == "delay":
        _delay_table(rows, title)
    else:
        _table(rows, title)

    bad = [r for r in rows if r["success_rate"] != 1.0]
    for r in bad[:10]:
        print(f"FAIL {r['label']} {r['test']} unit {r['unit']}: "
              f"success {r['success_rate']:.3f} one_rates {r['one_rates']}")
    print(f"{len(bad)} of {len(rows)} unit rows below 1.0")
    return 1 if bad else 0


def _dd_variants(text):
    return [None if v.lower() == "none" else v for v in text.split(",") if v]


def submit(args):
    """Transpile every probe for every DD variant and submit one job."""
    out = Path(args.out)
    if (out / "probe.json").exists():
        sys.exit(f"{out / 'probe.json'} exists - refusing to overwrite")

    qubits, _, pairs, _ = _load_contract(args.layout_json, args.coupling)
    variants = _dd_variants(args.dd_variants)

    from hardware.providers.base import load_keys
    from hardware.providers.ibm import get_service
    service = get_service(load_keys(("ibm_API", "ibm_instance")),
                          args.backend)
    backend = service.backend(args.backend)

    delays = _parse_delays(args.delays_us)
    meas_us = args.meas_us
    if args.suite == "delay":
        if backend.dt is None:
            sys.exit(f"{args.backend}: backend.dt is None - the delay "
                     f"suite needs dt to express the delays in samples")
        if meas_us is None:
            meas_us = _median_measure_us(backend.target, qubits)
        print(f"suite delay: dt={backend.dt * 1e9:.4f} ns, "
              f"meas_us={meas_us:.3f} us, delays_us={list(delays)}")
        probes = build_probes(qubits, pairs, suite="delay",
                              delays_us=delays, meas_us=meas_us,
                              dt=backend.dt)
    else:
        probes = build_probes(qubits, pairs)

    circuits, pubs = [], []
    for dd in variants:
        for probe, tqc in zip(probes, transpile_probes(probes, backend,
                                                       qubits, dd)):
            pubs.append({"index": len(circuits), "dd": _dd_name(dd),
                         "name": probe.name, "test": probe.test,
                         "units": [list(u) for u in probe.units],
                         "clbits": probe.clbits,
                         "expected": probe.expected,
                         "delay_us": probe.delay_us})
            circuits.append(tqc)

    job_id = None
    if args.dry_run:
        print(f"--dry-run: {len(circuits)} PUBs not submitted")
    else:
        use_repo()
        from qiskit_ibm_runtime import SamplerV2
        job_id = SamplerV2(mode=backend).run(circuits,
                                             shots=args.shots).job_id()
        print(f"job {job_id}: {len(circuits)} PUBs x {args.shots} shots")

    out.mkdir(parents=True, exist_ok=True)
    meta = {"backend": args.backend, "job_id": job_id, "shots": args.shots,
            "qubits": qubits, "pairs": [list(p) for p in pairs],
            "suite": args.suite, "delays_us": [float(d) for d in delays],
            "meas_us": None if meas_us is None else float(meas_us),
            "dt": backend.dt,
            "dd_variants": [_dd_name(dd) for dd in variants],
            "submitted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "dry_run": bool(args.dry_run), "pubs": pubs}
    with open(out / "probe.json", "w") as f:
        json.dump(meta, f, indent=2)
    from qiskit import qpy
    with open(out / "circuits.qpy", "wb") as f:
        qpy.dump(circuits, f)
    print(f"wrote {out / 'probe.json'} and {out / 'circuits.qpy'}")
    return 0


def _probes_from_meta(meta):
    """Probe records (no circuit) in PUB order, for evaluate()."""
    probes = []
    for pub in meta["pubs"]:
        exp = pub["expected"]
        exp = exp if exp == "equal" else tuple(exp)
        probes.append(Probe(name=pub["name"], test=pub["test"],
                            circuit=None,
                            units=[tuple(u) for u in pub["units"]],
                            clbits=[list(c) for c in pub["clbits"]],
                            expected=exp, delay_us=pub.get("delay_us")))
    return probes


def analyze(args):
    """Evaluate a submitted job (or a noiseless replay) into a summary."""
    out = Path(args.out)
    meta = json.load(open(out / "probe.json"))
    suite = meta.get("suite", "base")     # v1 files have no suite key
    from qiskit import qpy
    with open(out / "circuits.qpy", "rb") as f:
        circuits = qpy.load(f)
    if len(circuits) != len(meta["pubs"]):
        sys.exit(f"{out / 'circuits.qpy'} holds {len(circuits)} circuits, "
                 f"probe.json {len(meta['pubs'])} PUBs")

    if args.simulate:
        if args.simulate != "noiseless":
            sys.exit(f"--simulate {args.simulate} is not supported "
                     f"(only 'noiseless')")
        bits = _bit_arrays(_aer_sampler().run(circuits,
                                              shots=meta["shots"]).result())
        summary_name = "summary_noiseless.csv"
    else:
        if not meta.get("job_id"):
            sys.exit("probe.json has no job_id (dry run) - nothing to read")
        from hardware.providers.base import load_keys
        from hardware.providers.ibm import get_service
        service = get_service(load_keys(("ibm_API", "ibm_instance")),
                              meta["backend"])
        bits = _bit_arrays(service.job(meta["job_id"]).result())
        summary_name = "summary.csv"

    probes = _probes_from_meta(meta)
    rows = []
    for dd in meta["dd_variants"]:
        idx = [i for i, p in enumerate(meta["pubs"]) if p["dd"] == dd]
        rows += evaluate([probes[i] for i in idx], [bits[i] for i in idx],
                         label=dd)

    cols = ("label", "test", "probe", "unit", "shots", "success_rate",
            "one_rates")
    if suite == "delay":
        cols = ("label", "test", "probe", "unit", "delay_us", "shots",
                "success_rate", "one_rates")

    def _cell(r, c):
        if c == "one_rates":
            return ";".join(f"{v:.4f}" for v in r[c])
        if c == "delay_us":
            return "" if r[c] is None else f"{r[c]:g}"
        return r[c]

    with open(out / summary_name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([_cell(r, c) for c in cols])
    title = f"analyze {meta['backend']} ({args.simulate or 'job'})"
    if suite == "delay":
        _delay_table(rows, title)
    else:
        _table(rows, title)
    print(f"wrote {out / summary_name}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--repo", default=None,
                    help="checkout root (default: parent of the script's "
                         "folder)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("selftest", help="noiseless Aer check of every probe")
    p.add_argument("--coupling", default=None)
    p.add_argument("--layout-json", default=None)
    p.add_argument("--shots", type=int, default=200)
    p.add_argument("--suite", choices=("base", "delay"), default="base")

    p = sub.add_parser("submit", help="submit all probes as one job")
    p.add_argument("--backend", required=True)
    p.add_argument("--layout-json", required=True)
    p.add_argument("--coupling", default=None)
    p.add_argument("--shots", type=int, required=True)
    p.add_argument("--suite", choices=("base", "delay"), default="base")
    p.add_argument("--delays-us", default="0,0.5,1,2,4",
                   help="delay-suite delays in microseconds (comma list)")
    p.add_argument("--meas-us", type=float, default=None,
                   help="measurement duration in microseconds (default: "
                        "median measure duration of the layout qubits)")
    p.add_argument("--dd-variants", default="none,XX4")
    p.add_argument("--out", required=True)
    p.add_argument("--dry-run", action="store_true")

    p = sub.add_parser("analyze", help="evaluate a job into summary.csv")
    p.add_argument("--out", required=True)
    p.add_argument("--simulate", default=None)

    args = ap.parse_args(argv)
    root = use_repo(args.repo)
    if args.cmd == "selftest":
        if args.layout_json is None:
            args.layout_json = str(root / "hardware" / "runs" /
                                   "ibm_yonsei_20261118-120659" / "job.json")
        if args.coupling is None:
            args.coupling = str(Path(args.layout_json).parent /
                                "coupling.json")
    return {"selftest": selftest, "submit": submit,
            "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
