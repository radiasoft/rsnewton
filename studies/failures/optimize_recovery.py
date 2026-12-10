"""Fail one element (RF cavity or solenoid) and re-tune its neighbors with PyBOBYQA.

Run from the study directory, which holds nominal.stat and the field maps:

    python optimize_recovery.py CAV050 template.i --host 3
    python optimize_recovery.py SOL010 SOL008_to_end/SOL008_to_D234.i --launcher mpirun --ranks 4
    python optimize_recovery.py SOL010 template.i --initial-only
    python optimize_recovery.py SOL008 template.i --lower 0.5 --upper 0.3

The element type, the attribute that is zeroed and the neighbor knobs that
are tuned come from `failure_common.ELEMENTS`. OPAL runs with rsmpi on
cluster --host by default, or locally with --launcher mpirun.

Outputs, in the current directory:
    initial_<ELEM>.{i,stat,h5}       failed, uncorrected run
    bounds_<ELEM>.csv                knob bounds used by the optimization
    optimization_history_<ELEM>.csv  every PyBOBYQA evaluation
    optimal_<ELEM>.{i,stat,h5}       failed run with best neighbor settings

:copyright: Copyright (c) 2026 RadiaSoft LLC.  All Rights Reserved.
:license: https://www.apache.org/licenses/LICENSE-2.0.html
"""

from pykern.pkcollections import PKDict
from pykern.pkdebug import pkdc, pkdlog, pkdp
import argparse
import csv
import failure_common
import numpy
import os
import pybobyqa

_NOMINAL_STAT = "nominal.stat"

#: initial and optimal runs keep only the final phase space in their .h5
#: (all the plots read); dumping every 100 steps is ~0.5 GB per run
_PSDUMPFREQ = 0


def main(
    failed,
    template_file,
    ranks=None,
    initial_only=False,
    lower=None,
    upper=None,
    launcher=failure_common.LAUNCHERS[0],
    host=1,
):
    c = _config(failure_common.element_type(failed), lower, upper)
    n = failure_common.neighbors(
        failure_common.discover(template_file, failure_common.element_type(failed)),
        failed,
        c.n_adjacent,
    )
    print("=== Starting Failure Recovery Optimization ===")
    print(f"Failed element: {failed}")
    print(f"Tuning {len(n)} neighbors: {', '.join(n)}")
    failure_common.link_inputs(template_file)
    s = PKDict(
        failed=failed,
        host=host,
        knobs=[(e, k) for e in n for k in c.knobs],
        launcher=launcher,
        nominal=failure_common.read_nominal(_NOMINAL_STAT),
        ranks=ranks,
        template_file=template_file,
        zstop=failure_common.read_zstop(template_file),
    )
    _run_initial(s)
    if initial_only:
        return
    r = _optimize(s, c)
    print("\n--- Optimization Finished ---")
    print(f"Best Penalty Found: {r.f:.2f}")
    print("\n[Phase 3] Running final optimized lattice...")
    f = f"optimal_{failed}.i"
    failure_common.generate_run_file(
        template_file, f, failed, _PSDUMPFREQ, _updates(s.knobs, r.x)
    )
    if not _run_opal(s, f):
        print(f"[!] Final OPAL run failed for {f}")
        return
    print(f"Final Penalty: {_penalty(s, f):.2f}")
    print("\n[Success] Complete! You can compare the phase spaces of:")
    print(f"  initial_{failed}.h5")
    print(f"  optimal_{failed}.h5")


def _config(element_type, lower, upper):
    """Element type's config, its knob bounds replaced by `lower`/`upper` if given"""
    rv = failure_common.ELEMENTS[element_type]
    if lower is None and upper is None:
        return rv
    if len(rv.knobs) != 1:
        raise ValueError(
            f"--lower/--upper need an element type with one knob; {element_type} has {len(rv.knobs)}"
        )
    k = rv.knobs[0]
    return PKDict(
        rv,
        knobs=(
            PKDict(
                k,
                lower=k.lower if lower is None else lower,
                upper=k.upper if upper is None else upper,
            ),
        ),
    )


def _optimize(state, config):
    """Tune neighbor knobs with PyBOBYQA, logging every evaluation to CSV"""
    print("\n[Phase 2] Optimizing neighbor knobs...")
    x0 = []
    b = ([], [])
    for e, k in state.knobs:
        v = failure_common.nominal_value(state.template_file, e, k.attr)
        s = abs(v) if k.relative else 1.0
        x0.append(v)
        b[0].append(v - s * k.lower)
        b[1].append(v + s * k.upper)
    _write_bounds(state, b)
    h = f"optimization_history_{state.failed}.csv"
    with open(h, "w", newline="") as f:
        csv.writer(f).writerow(
            ["Iteration", "Penalty"] + [f"{e}_{k.attr}" for e, k in state.knobs]
        )
    i = 0

    def _objective(x):
        nonlocal i
        i += 1
        f = f"opt_iter_{state.failed}.i"
        failure_common.generate_run_file(
            state.template_file, f, state.failed, 0, _updates(state.knobs, x)
        )
        p = (
            _penalty(state, f)
            if _run_opal(state, f)
            else failure_common.MAX_PENALTY
        )
        if i % 5 == 0 or i == 1:
            print(f"  Iter {i:03d} | Penalty: {p:8.2f}")
        with open(h, "a", newline="") as o:
            csv.writer(o).writerow([i, p] + list(x))
        failure_common.remove_outputs(f)
        return p

    return pybobyqa.solve(
        _objective,
        numpy.array(x0),
        bounds=(numpy.array(b[0]), numpy.array(b[1])),
        maxfun=config.maxfun,
        rhobeg=config.rhobeg,
        rhoend=config.rhoend,
    )


def _penalty(state, run_file):
    return failure_common.extract_penalty(
        run_file[:-2] + ".stat", state.nominal, state.zstop
    )


def _run_initial(state):
    """Run the failed, uncorrected lattice unless already done"""
    f = f"initial_{state.failed}.i"
    if os.path.exists(f"initial_{state.failed}.h5"):
        print(f"  -> [Skip] initial_{state.failed}.h5 already exists.")
        return
    print("\n[Phase 1] Evaluating unoptimized failure...")
    failure_common.generate_run_file(state.template_file, f, state.failed, _PSDUMPFREQ)
    if not _run_opal(state, f):
        print(f"[!] Initial OPAL run failed for {f}")
    print(f"Initial Penalty: {_penalty(state, f):.2f}")


def _run_opal(state, run_file):
    return failure_common.run_opal(
        run_file, state.ranks, launcher=state.launcher, host=state.host
    )


def _updates(knobs, x):
    """Map flat optimizer vector `x` onto {element: {attr: value}}"""
    rv = PKDict()
    for (e, k), v in zip(knobs, x):
        rv.setdefault(e, PKDict())[k.attr] = v
    return rv


def _write_bounds(state, bounds):
    """Record absolute knob bounds; plot_failures reads them"""
    with open(f"bounds_{state.failed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["knob", "lower", "upper"])
        for (e, k), l, u in zip(state.knobs, *bounds):
            w.writerow([f"{e}_{k.attr}", l, u])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("failed", help="element to fail, e.g. CAV050 or SOL010")
    p.add_argument("template", nargs="?", default="template.i")
    p.add_argument(
        "--host",
        type=int,
        default=1,
        help="cluster host for rsmpi (default 1); ignored by mpirun",
    )
    p.add_argument(
        "--initial-only",
        action="store_true",
        help="only run the failed, uncorrected lattice (screening)",
    )
    p.add_argument(
        "--launcher",
        choices=failure_common.LAUNCHERS,
        default=failure_common.LAUNCHERS[0],
        help="rsmpi (cluster, default) or mpirun (local)",
    )
    p.add_argument(
        "--lower",
        type=float,
        help="knob may go down by this (fraction of nominal if relative); overrides config",
    )
    p.add_argument(
        "--ranks",
        type=int,
        help=f"MPI ranks per OPAL run (default {failure_common.RSMPI_RANKS} for rsmpi,"
        + f" {failure_common.MAX_CORES} for mpirun)",
    )
    p.add_argument(
        "--upper",
        type=float,
        help="knob may go up by this (fraction of nominal if relative); overrides config",
    )
    a = p.parse_args()
    main(
        a.failed.upper(),
        a.template,
        ranks=a.ranks,
        initial_only=a.initial_only,
        lower=a.lower,
        upper=a.upper,
        launcher=a.launcher,
        host=a.host,
    )
