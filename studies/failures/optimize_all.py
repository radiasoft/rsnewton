"""Screen and optimize failures of every element of one type.

Run from the study directory (template, nominal.stat, field maps).

OPAL runs with rsmpi by default: --hosts failures run at once, each on its
own cluster host (1..hosts) with --ranks ranks (default
`failure_common.RSMPI_RANKS`). With --launcher mpirun they run on the local
machine instead: --jobs failures at once, jobs * ranks at most
`failure_common.MAX_CORES`.

First screen: run each failed, uncorrected lattice and write
screening_<TYPE>.csv:

    python optimize_all.py --element CAV --screen --hosts 6

Then optimize the failures whose screened penalty is at least
--min-penalty (0 for all), worst first, so the important ones finish first:

    python optimize_all.py --element CAV --hosts 6 --min-penalty 0
    python optimize_all.py --element SOL --launcher mpirun --jobs 14 --ranks 1

Rerun chosen failures with other knob bounds (fractions of nominal) in a
separate directory, so earlier results are kept:

    python optimize_all.py --element SOL --only SOL008,SOL009 --lower 0.5 --upper 0.3

Each failure runs from a checkpoint lattice (rsnewton trim-lattice)
starting at its first tuned neighbor, built on first use in <ELEM>_to_end/
and reused. Checkpoints are built on the local machine with mpirun.

:copyright: Copyright (c) 2026 RadiaSoft LLC.  All Rights Reserved.
:license: https://www.apache.org/licenses/LICENSE-2.0.html
"""

from pykern.pkcollections import PKDict
from pykern.pkdebug import pkdc, pkdlog, pkdp
import argparse
import concurrent.futures
import csv
import failure_common
import os
import queue
import shutil
import subprocess
import sys

#: last element of the beamline, passed to rsnewton trim-lattice
END_ELEMENT = "D234"

TEMPLATE_FILE = "template.i"

_OPTIMIZE_SCRIPT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "optimize_recovery.py"
)

_SCREEN_COLUMNS = (
    "element",
    "penalty",
    "transmission",
    "s_end",
    "emit_x_ratio",
    "emit_y_ratio",
    "emit_s_ratio",
    "energy_ratio",
)


def main():
    p = argparse.ArgumentParser(description="Failure screening and recovery optimization")
    p.add_argument(
        "--element",
        choices=sorted(failure_common.ELEMENTS),
        default="CAV",
        help="element type to fail",
    )
    p.add_argument(
        "--hosts",
        type=int,
        help="rsmpi: cluster hosts 1..HOSTS, one failure on each at a time (default 1)",
    )
    p.add_argument(
        "--jobs",
        type=int,
        help="mpirun: failures to run at once on the local machine (default 1)",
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
        "--min-penalty",
        type=float,
        default=1.0,
        help="optimize only failures whose screened penalty is at least this (default 1.0)",
    )
    p.add_argument(
        "--only",
        help="comma-separated failures to optimize, in place of the screening selection",
    )
    p.add_argument(
        "--ranks",
        type=int,
        help=f"MPI ranks per OPAL run (default {failure_common.RSMPI_RANKS} for rsmpi,"
        + f" {failure_common.MAX_CORES} for mpirun)",
    )
    p.add_argument(
        "--screen",
        action="store_true",
        help="only run each failed, uncorrected lattice and write screening_<TYPE>.csv",
    )
    p.add_argument(
        "--upper",
        type=float,
        help="knob may go up by this (fraction of nominal if relative); overrides config",
    )
    a = p.parse_args()
    n = _concurrency(p, a)
    e = failure_common.discover(TEMPLATE_FILE, a.element)
    print(f"Discovered {len(e)} {a.element} elements.")
    s = PKDict(
        elements=e,
        bounds=[
            x
            for n, v in (("--lower", a.lower), ("--upper", a.upper))
            if v is not None
            for x in (n, str(v))
        ],
        hosts=queue.Queue(),
        initial_only=a.screen,
        launcher=a.launcher,
        n_adjacent=failure_common.ELEMENTS[a.element].n_adjacent,
        ranks=a.ranks or failure_common.default_ranks(a.launcher),
    )
    # POSIT: one failure per slot; slots are rsmpi host ids (unused by mpirun)
    for h in range(1, n + 1):
        s.hosts.put(h)
    if a.screen:
        _run_all(s, e, n)
        _write_screening(s, f"screening_{a.element}.csv")
        print("\n=== Screening completed ===")
        return
    if a.only:
        t = [x.strip().upper() for x in a.only.split(",")]
        u = [x for x in t if x not in e]
        if u:
            p.error(f"unknown {a.element} elements: {', '.join(u)}")
        print(f"Optimizing {len(t)} chosen failures: {', '.join(t)}")
    else:
        t = _selected(f"screening_{a.element}.csv", a.min_penalty)
        print(
            f"Optimizing {len(t)} failures with penalty >= {a.min_penalty}: {', '.join(t)}"
        )
    _run_all(s, t, n)
    print("\n=== All failure optimization campaigns completed ===")


def _checkpoint(state, element):
    """Trimmed lattice starting at the first tuned neighbor of `element`,
    built if missing.

    Every run of the failure then starts as far downstream as possible.
    Falls back to `TEMPLATE_FILE` near the start of the linac (nothing
    upstream to skip) or if the build fails.

    POSIT: rsnewton trim-lattice keeps the start element in the trimmed
    lattice (beam is captured at its entrance), so it can still be tuned.
    """
    i = state.elements.index(element) - state.n_adjacent
    if i <= 0:
        return TEMPLATE_FILE
    c = state.elements[i]
    d = f"{c}_to_end"
    # POSIT: trim-lattice names its output <start>_to_<end>.i
    rv = os.path.join(d, f"{c}_to_{END_ELEMENT}.i")
    if os.path.exists(rv):
        return rv
    print(f"[Checkpointing] Building checkpoint {c} for {element}...")
    failure_common.check_free_disk()
    r = _rsnewton_script()
    if not r:
        print("  [!] Cannot locate the rsnewton script; using full lattice.")
        return TEMPLATE_FILE
    try:
        # run rsnewton with this interpreter to avoid pyenv shim
        # problems in non-interactive shells
        subprocess.run(
            [
                sys.executable,
                r,
                "lattice",
                "trim-lattice",
                TEMPLATE_FILE,
                c,
                END_ELEMENT,
                "--output-dir",
                d,
                "--opal-bin",
                "opal",
                "--mpi-ranks",
                str(state.ranks),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
        )
    except subprocess.CalledProcessError as e:
        print(f"  [!] Failed to generate checkpoint for {c}; using full lattice.")
        print("\n".join(e.stdout.strip().split("\n")[-15:]))
        return TEMPLATE_FILE
    # only the trimmed lattice and its beam file are needed
    shutil.rmtree(os.path.join(d, "precompute"), ignore_errors=True)
    print(f"  -> Checkpoint {c} ready.")
    return rv


def _concurrency(parser, args):
    """Failures to run at once: --hosts for rsmpi, --jobs for mpirun"""
    if args.launcher == "rsmpi":
        if args.jobs is not None:
            parser.error("--jobs is for --launcher mpirun; use --hosts with rsmpi")
        rv = args.hosts or 1
        if rv < 1 or (args.ranks is not None and args.ranks < 1):
            parser.error("--hosts and --ranks must be at least 1")
        return rv
    if args.hosts is not None:
        parser.error("--hosts is for --launcher rsmpi; use --jobs with mpirun")
    rv = args.jobs or 1
    r = args.ranks or failure_common.default_ranks(args.launcher)
    if rv < 1 or r < 1 or rv * r > failure_common.MAX_CORES:
        parser.error(
            f"jobs * ranks must be between 1 and {failure_common.MAX_CORES}, got {rv} * {r}"
        )
    return rv


def _rsnewton_script():
    try:
        return subprocess.check_output(["pyenv", "which", "rsnewton"], text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return shutil.which("rsnewton")


def _run_all(state, elements, jobs):
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as x:
        for f in [x.submit(_run_one, state, e) for e in elements]:
            # surface exceptions from worker threads
            f.result()


def _run_one(state, element):
    """Screen or optimize the failure of `element` unless already done"""
    if os.path.exists(
        f"initial_{element}.h5" if state.initial_only else f"optimal_{element}.h5"
    ):
        print(f"Skipping {element} (output already exists).")
        return
    try:
        t = _checkpoint(state, element)
    except OSError as e:
        print(f"[!] Skipping {element}: {e}")
        return
    l = f"{'screen' if state.initial_only else 'optimize'}_{element}.log"
    h = state.hosts.get()
    try:
        print(
            f"Starting {element} (using {t}"
            + (f", host {h}" if state.launcher == "rsmpi" else "")
            + f", log {l})..."
        )
        with open(l, "w") as o:
            r = subprocess.run(
                [
                    sys.executable,
                    _OPTIMIZE_SCRIPT,
                    element,
                    t,
                    "--ranks",
                    str(state.ranks),
                    "--launcher",
                    state.launcher,
                    "--host",
                    str(h),
                ]
                + (["--initial-only"] if state.initial_only else state.bounds),
                stdout=o,
                stderr=subprocess.STDOUT,
            )
    finally:
        state.hosts.put(h)
    if r.returncode != 0:
        print(f"[!] {element} failed, see {l}")
        return
    print(f"Finished {element}.")


def _screen_row(nominal, element):
    """Screening summary of initial_<element>.stat against `nominal`"""
    f = f"initial_{element}.stat"
    try:
        z = failure_common.read_zstop(f"initial_{element}.i")
    except FileNotFoundError:
        return PKDict(element=element, penalty=failure_common.MAX_PENALTY)
    rv = PKDict(element=element, penalty=failure_common.extract_penalty(f, nominal, z))
    try:
        d = failure_common.read_opal_stat(f)
    except (FileNotFoundError, ValueError):
        return rv
    if d.empty:
        return rv
    l = d.iloc[-1]
    rv.transmission = l["numParticles"] / d.iloc[0]["numParticles"]
    rv.s_end = l["s"]
    for k in ("emit_x", "emit_y", "emit_s", "energy"):
        rv[f"{k}_ratio"] = l[k] / nominal[k]
    return rv


def _selected(screening_file, min_penalty):
    """Elements to optimize from `screening_file`, worst first"""
    if not os.path.exists(screening_file):
        raise FileNotFoundError(f"{screening_file} not found; run with --screen first")
    with open(screening_file) as f:
        r = [
            (float(x["penalty"]), x["element"])
            for x in csv.DictReader(f)
            if float(x["penalty"]) >= min_penalty
        ]
    return [e for _, e in sorted(r, reverse=True)]


def _write_screening(state, path):
    n = failure_common.read_nominal("nominal.stat")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_SCREEN_COLUMNS)
        w.writeheader()
        for e in state.elements:
            w.writerow(_screen_row(n, e))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
