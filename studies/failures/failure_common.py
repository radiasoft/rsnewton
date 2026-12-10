"""Shared helpers for single-element failure and recovery studies.

An element (RF cavity or solenoid) is failed by scaling its field to ~zero,
then neighboring elements of the same type are re-tuned to recover the beam.
`ELEMENTS` defines, per element type, which attribute is zeroed and which
attributes of the neighbors are tuned.

:copyright: Copyright (c) 2026 RadiaSoft LLC.  All Rights Reserved.
:license: https://www.apache.org/licenses/LICENSE-2.0.html
"""

from pykern.pkcollections import PKDict
from pykern.pkdebug import pkdc, pkdlog, pkdp
import errno
import glob
import math
import os
import pandas
import re
import shutil
import subprocess

#: element types keyed by name prefix. `knobs` are tuned on the
#: `n_adjacent` same-type neighbors on each side of the failed element;
#: `lower` and `upper` bound how far a knob may move down and up from
#: nominal: fractions of nominal when `relative`, else absolute offsets.
#: `maxfun`, `rhobeg` and `rhoend` are passed to PyBOBYQA (unscaled units).
#: CAV keeps the settings of the completed cavity study (rhoend is
#: PyBOBYQA's default); SOL stops earlier since 4 knobs need far fewer
#: evaluations and OPAL noise makes finer steps meaningless.
ELEMENTS = PKDict(
    CAV=PKDict(
        fail_attr="VOLT",
        knobs=(
            PKDict(attr="VOLT", lower=0.2, relative=True, upper=0.2),
            PKDict(attr="LAG", lower=0.4, relative=False, upper=0.4),
        ),
        maxfun=150,
        n_adjacent=5,
        rhobeg=0.05,
        rhoend=1e-8,
    ),
    SOL=PKDict(
        fail_attr="KS",
        knobs=(PKDict(attr="KS", lower=0.3, relative=True, upper=0.3),),
        maxfun=60,
        n_adjacent=2,
        rhobeg=0.1,
        rhoend=1e-3,
    ),
)

#: value written to the failed element's `fail_attr`
FAILED_VALUE = 1.0e-6

#: OPAL launchers: rsmpi runs on cluster host --host (the default, as in the
#: original cavity study); mpirun runs on the local machine
LAUNCHERS = ("rsmpi", "mpirun")

#: total cores OPAL runs may use at once on the local machine
MAX_CORES = 14

#: returned for runs that crash, lose the beam, or stop short
MAX_PENALTY = 1e6

#: no OPAL run starts with less free disk than this
MIN_FREE_GB = 2.0

#: default MPI ranks for one rsmpi OPAL run (one cluster host)
RSMPI_RANKS = 16

_ELEMENT_RE = re.compile(r'^\s*"?([A-Z0-9_]+)"?\s*:')
_NUM = r"([+-]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"

#: a placed element, e.g. `"SOL001#0": "SOL001",elemedge=0.0864;`
_PLACEMENT_RE = re.compile(
    r'^\s*"[A-Za-z0-9_]+#\d+"\s*:\s*"([A-Za-z0-9_]+)"\s*,\s*elemedge\s*=\s*([-+0-9.eE]+)',
    re.MULTILINE,
)
_QUOTED_FILE_RE = re.compile(r'(?:fmapfn|fname)\s*=\s*"([^"]+)"', re.IGNORECASE)

#: tracking ends within a few statdumpfreq samples of zstop, so the last
#: stat row may sit short of it (previously hardcoded as 147.5 m for
#: zstop=148.345 m)
_S_END_TOLERANCE = 0.85

_ZSTOP_RE = re.compile(r"\bzstop\s*=\s*" + _NUM, re.IGNORECASE)


def check_free_disk(path="."):
    """Raise OSError(ENOSPC) if `path`'s filesystem has less than `MIN_FREE_GB` free"""
    f = shutil.disk_usage(path).free / 1e9
    if f < MIN_FREE_GB:
        raise OSError(
            errno.ENOSPC,
            f"only {f:.1f} GB free on {os.path.abspath(path)}, need {MIN_FREE_GB} GB",
        )


def default_ranks(launcher):
    """MPI ranks per OPAL run: a whole cluster host for rsmpi, all local cores for mpirun"""
    return RSMPI_RANKS if launcher == "rsmpi" else MAX_CORES


def discover(template_file, prefix):
    """Element names starting with `prefix`, in definition order"""
    rv = []
    with open(template_file) as f:
        for l in f:
            n = _element_name(l)
            if n and n.startswith(prefix):
                rv.append(n)
    if not rv:
        raise ValueError(f"no {prefix} elements found in {template_file}")
    return rv


def element_type(name):
    """Prefix key into `ELEMENTS` for element `name`"""
    p = name[:3].upper()
    if p not in ELEMENTS:
        raise ValueError(f"unknown element type for {name}, expecting {list(ELEMENTS)}")
    return p


def extract_penalty(stat_file, nominal, zstop):
    """Penalty for a run: particle loss, emittance growth and energy error
    relative to `nominal` (see `read_nominal`). `MAX_PENALTY` if the stat
    file is missing/unparseable, the beam dies, or tracking stops short of
    `zstop`.
    """
    loss_weight = 100.0
    emit_weight = 50.0
    energy_weight = 100.0
    try:
        d = read_opal_stat(stat_file)
    except (FileNotFoundError, ValueError) as e:
        pkdlog("{}: {}", stat_file, e)
        return MAX_PENALTY
    if d.empty:
        return MAX_PENALTY
    n0 = d.iloc[0]["numParticles"]
    last = d.iloc[-1]
    t = last["numParticles"] / n0 if n0 > 0 else 0.0
    if t < 0.05 or last["s"] < zstop - _S_END_TOLERANCE:
        return MAX_PENALTY
    # max(0, ...) so the optimizer isn't rewarded for shrinking below nominal;
    # squared so a blowup in a single plane dominates
    g = [max(0, (last[k] - nominal[k]) / nominal[k]) for k in ("emit_x", "emit_y", "emit_s")]
    return (
        loss_weight * (math.exp((1.0 - t) * 10) - 1.0)
        + emit_weight * (g[0] ** 2 + g[1] ** 2 + (g[2] * 2.0) ** 2)
        + energy_weight * abs(last["energy"] - nominal.energy) / nominal.energy
    )


def generate_run_file(template_file, output_file, failed, psdumpfreq, updates=None):
    """Write `output_file` from `template_file` with `failed` element's
    field set to `FAILED_VALUE` and `updates` ({name: {attr: value}}) applied.
    """
    a = ELEMENTS[element_type(failed)].fail_attr
    u = updates or {}
    rv = []
    with open(template_file) as f:
        for l in f:
            if "psdumpfreq" in l.lower():
                l = _set_attr(l, "psdumpfreq", psdumpfreq)
            n = _element_name(l)
            if n == failed:
                l = _set_attr(l, a, FAILED_VALUE)
            elif n in u:
                for k, v in u[n].items():
                    l = _set_attr(l, k, f"{v:.8g}")
            rv.append(l)
    with open(output_file, "w") as f:
        f.writelines(rv)


def link_inputs(template_file):
    """Symlink files referenced by `template_file` (field maps, distribution)
    into the current directory, so run files generated from a checkpoint
    template in another directory can find its beam file.
    """
    d = os.path.dirname(os.path.abspath(template_file))
    if d == os.getcwd():
        return
    with open(template_file) as f:
        for n in set(_QUOTED_FILE_RE.findall(f.read())):
            if os.path.lexists(n):
                continue
            try:
                os.symlink(os.path.join(d, n), n)
            except FileExistsError:
                # another worker linked it first
                pass


def neighbors(elements, failed, n_adjacent):
    """Up to `n_adjacent` elements on each side of `failed`"""
    i = elements.index(failed)
    return elements[max(0, i - n_adjacent) : i] + elements[i + 1 : i + n_adjacent + 1]


def nominal_value(template_file, name, attr):
    """Value of `attr` on element `name` in `template_file`"""
    with open(template_file) as f:
        for l in f:
            if _element_name(l) == name:
                m = re.search(rf"\b{attr}\s*=\s*{_NUM}", l, re.IGNORECASE)
                if not m:
                    raise ValueError(f"{attr} not found on {name} in {template_file}")
                return float(m.group(1))
    raise ValueError(f"{name} not found in {template_file}")


def placements(lattice_file):
    """{element name: entrance edge s [m]} for elements placed in the beamline.

    Checkpoint lattices measure s from their start element, so comparing
    the same element here and in the full template gives a run's s offset.
    """
    rv = PKDict()
    with open(lattice_file) as f:
        for m in _PLACEMENT_RE.finditer(f.read()):
            rv.setdefault(m.group(1).upper(), float(m.group(2)))
    return rv


def read_nominal(stat_file):
    """Final emittances and energy of the nominal (unfailed) run"""
    d = read_opal_stat(stat_file).iloc[-1]
    return PKDict({k: d[k] for k in ("emit_x", "emit_y", "emit_s", "energy")})


def read_opal_stat(path):
    """Parse an ASCII SDDS OPAL .stat file into a DataFrame"""
    with open(path) as f:
        lines = f.readlines()
    h = []
    s = None
    in_column = False
    in_data = False
    for i, l in enumerate(lines):
        c = l.strip()
        if c.startswith("&column"):
            in_column = True
        elif in_column:
            if c.startswith("name="):
                h.append(c.split("=")[1].strip(",\"' "))
            elif c == "&end":
                in_column = False
        elif c.startswith("&data"):
            in_data = True
        elif in_data and c == "&end":
            s = i + 1
            break
    if not h or s is None:
        raise ValueError(f"could not parse SDDS headers or data in {path}")
    rv = []
    for l in lines[s:]:
        p = l.split()
        # skip partial or garbled rows
        if len(p) != len(h):
            continue
        try:
            float(p[0])
        except ValueError:
            continue
        rv.append(p)
    return pandas.DataFrame(rv, columns=h).apply(pandas.to_numeric, errors="coerce")


def read_zstop(template_file):
    """`zstop` of the track command in `template_file`"""
    with open(template_file) as f:
        m = _ZSTOP_RE.search(f.read())
    if not m:
        raise ValueError(f"zstop not found in {template_file}")
    return float(m.group(1))


def remove_outputs(run_file):
    """Remove `run_file` and everything OPAL wrote for it, including data/"""
    b = run_file[:-2]
    for f in [b + e for e in (".i", ".stat", ".lbal", ".h5")] + glob.glob(
        os.path.join("data", glob.escape(os.path.basename(b)) + "_*")
    ):
        if os.path.exists(f):
            os.remove(f)


def run_opal(
    input_file, ranks=None, launcher=LAUNCHERS[0], host=1, timeout_sec=4 * 3600
):
    """Run OPAL with `ranks` ranks (default: `default_ranks`); True on success.

    rsmpi runs on cluster `host`; mpirun runs locally and ignores `host`.
    Raises OSError(ENOSPC) instead of starting with too little free disk
    (see `check_free_disk`). The timeout only guards against hung runs: a
    full lattice takes ~5 min on 14 ranks and proportionally longer on
    fewer.
    """
    if launcher not in LAUNCHERS:
        raise ValueError(f"unknown launcher={launcher}, expecting one of {LAUNCHERS}")
    r = str(ranks or default_ranks(launcher))
    check_free_disk()
    try:
        subprocess.run(
            (
                ["rsmpi", "-n", r, "-h", str(host)]
                if launcher == "rsmpi"
                else ["mpirun", "-n", r]
            )
            + ["opal", input_file],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True,
            timeout=timeout_sec,
        )
        return True
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
        return False


def _element_name(line):
    m = _ELEMENT_RE.match(line)
    return m.group(1).upper() if m else None


def _set_attr(line, attr, value):
    rv, c = re.subn(
        rf"(\b{attr}\s*=\s*)[^,;]+",
        lambda m: m.group(1) + str(value),
        line,
        count=1,
        flags=re.IGNORECASE,
    )
    if c == 0:
        raise ValueError(f"{attr} not found in line: {line}")
    return rv
