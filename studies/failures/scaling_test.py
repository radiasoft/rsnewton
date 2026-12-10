"""Measure OPAL throughput for different jobs x ranks splits of the local cores.

For each split, launches `jobs` identical OPAL runs at once, each on `ranks`
MPI ranks, and times the batch. Throughput (runs/hour) picks the --jobs and
--ranks for optimize_all.py --launcher mpirun.

Run from the study directory (template, field maps, distribution):

    python scaling_test.py
    python scaling_test.py --configs 1x14,2x7,4x3 --zstop 20

Runs use the failed lattice from the screening step (same workload as the
campaign), truncated at --zstop to keep the test short: the cost per time
step depends on particle count and space charge mesh, not on beam energy,
so ratios between splits carry over to full-length runs.

Work files go in scaling_test/; results are appended to scaling_test.csv.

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
import re
import time

_RESULTS_FILE = "scaling_test.csv"

_WORK_DIR = "scaling_test"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--configs",
        default="1x14,2x7,3x4,4x3,7x2",
        help="comma separated JOBSxRANKS splits (default 1x14,2x7,3x4,4x3,7x2)",
    )
    p.add_argument(
        "--failed",
        default="SOL005",
        help="element to fail (default SOL005, inside the default zstop)",
    )
    p.add_argument("--template", default="template.i")
    p.add_argument(
        "--zstop",
        type=float,
        default=10.0,
        help="stop tracking at this s [m] (default 10; 0 for the template's zstop)",
    )
    a = p.parse_args()
    c = [_parse_config(x) for x in a.configs.split(",")]
    for j, r in c:
        if j * r > failure_common.MAX_CORES:
            p.error(f"{j}x{r} exceeds {failure_common.MAX_CORES} cores")
    t = os.path.abspath(a.template)
    os.makedirs(_WORK_DIR, exist_ok=True)
    os.chdir(_WORK_DIR)
    failure_common.link_inputs(t)
    f = _run_file(t, a.failed.upper(), a.zstop)
    print(f"Lattice: {a.template} with {a.failed.upper()} failed, zstop={failure_common.read_zstop(f)} m")
    rv = []
    for j, r in c:
        print(f"\n[{j}x{r}] {j} run(s) at once, {r} ranks each...")
        rv.append(_measure(f, j, r))
        print(
            f"  wall {rv[-1].wall_sec:.0f} s, {rv[-1].ok}/{j} ok,"
            + f" {rv[-1].runs_per_hour:.1f} runs/hour"
        )
    os.chdir("..")
    _report(rv, a)


def _measure(run_file, jobs, ranks):
    """Run `jobs` copies of `run_file` at once on `ranks` ranks each"""
    f = []
    for k in range(jobs):
        n = f"scale_{jobs}x{ranks}_{k}.i"
        # stale output from an earlier test would count as success
        if os.path.exists(n[:-2] + ".stat"):
            os.remove(n[:-2] + ".stat")
        with open(run_file) as i, open(n, "w") as o:
            o.write(i.read())
        f.append(n)
    s = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as x:
        r = list(x.map(lambda n: failure_common.run_opal(n, ranks, launcher="mpirun"), f))
    w = time.monotonic() - s
    # a run "succeeds" only if it reached zstop; count those
    z = failure_common.read_zstop(run_file)
    ok = sum(
        1
        for n, v in zip(f, r)
        if v and _s_end(n[:-2] + ".stat") >= z - 0.5
    )
    return PKDict(
        jobs=jobs,
        ok=ok,
        ranks=ranks,
        runs_per_hour=ok * 3600.0 / w,
        wall_sec=w,
    )


def _parse_config(text):
    m = re.fullmatch(r"\s*(\d+)\s*x\s*(\d+)\s*", text)
    if not m:
        raise ValueError(f"invalid config '{text}', expecting JOBSxRANKS e.g. 4x3")
    return int(m.group(1)), int(m.group(2))


def _report(results, args):
    b = results[0].runs_per_hour
    print(f"\n{'split':>6} {'wall s':>8} {'ok':>5} {'runs/h':>8} {'vs ' + _split(results[0]):>9}")
    for r in results:
        print(
            f"{_split(r):>6} {r.wall_sec:8.0f} {r.ok:>2}/{r.jobs:<2} {r.runs_per_hour:8.1f}"
            + f" {r.runs_per_hour / b if b else 0:8.2f}x"
        )
    n = not os.path.exists(_RESULTS_FILE)
    with open(_RESULTS_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if n:
            w.writerow(
                ["date", "failed", "zstop", "jobs", "ranks", "ok", "wall_sec", "runs_per_hour"]
            )
        for r in results:
            w.writerow(
                [
                    time.strftime("%Y-%m-%d %H:%M"),
                    args.failed.upper(),
                    args.zstop,
                    r.jobs,
                    r.ranks,
                    r.ok,
                    f"{r.wall_sec:.1f}",
                    f"{r.runs_per_hour:.2f}",
                ]
            )
    print(f"\nAppended to {_RESULTS_FILE}")
    print(
        "Use the highest runs/h split as"
        + " optimize_all.py --launcher mpirun --jobs JOBS --ranks RANKS"
    )


def _run_file(template, failed, zstop):
    """Failed lattice, truncated at `zstop` if given"""
    rv = "scale_base.i"
    failure_common.generate_run_file(template, rv, failed, 0)
    if zstop <= 0:
        return rv
    with open(rv) as f:
        t = f.read()
    t, c = re.subn(
        r"(\bzstop\s*=\s*)[^,;]+", lambda m: m.group(1) + repr(zstop), t, count=1, flags=re.IGNORECASE
    )
    if c != 1:
        raise ValueError(f"zstop not found in {template}")
    with open(rv, "w") as f:
        f.write(t)
    return rv


def _s_end(stat_file):
    try:
        return failure_common.read_opal_stat(stat_file)["s"].iloc[-1]
    except (FileNotFoundError, ValueError, IndexError):
        return 0.0


def _split(result):
    return f"{result.jobs}x{result.ranks}"


if __name__ == "__main__":
    main()
