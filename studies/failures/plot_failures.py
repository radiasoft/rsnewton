"""Plots for single-element failure and recovery studies (cavities or solenoids).

    import plot_failures
    d = plot_failures.load("opal/20260710_25mA/sol_failures", "SOL")
    plot_failures.summary(d)
    plot_failures.plot_severity(d)
    plot_failures.plot_recovery(d)
    plot_failures.plot_components(d)
    plot_failures.plot_knobs(d)
    plot_failures.plot_envelopes(d, "SOL008")
    plot_failures.plot_phase_space(d, "SOL008")
    plot_failures.plot_convergence(d)

`load` reads a study directory written by optimize_all.py / optimize_recovery.py:
template.i, nominal.stat, nominal.h5 (final nominal distribution),
screening_<TYPE>.csv, initial_*, optimal_*, optimization_history_*.csv
and optimize_*.log. Studies still running load what is done so far.

Positions are the element centers along the full lattice; checkpoint runs
(whose s starts at their checkpoint) are shifted back onto that axis.

Colors: failed (uncorrected) is categorical slot 2 orange drawn hollow,
recovered (optimized) is slot 1 blue drawn filled, nominal is a neutral gray
reference; validated with the dataviz skill's validate_palette.js (light).

:copyright: Copyright (c) 2026 RadiaSoft LLC.  All Rights Reserved.
:license: https://www.apache.org/licenses/LICENSE-2.0.html
"""

from pykern.pkcollections import PKDict
from pykern.pkdebug import pkdc, pkdlog, pkdp
import failure_common
import h5py
import matplotlib.colors
import matplotlib.pyplot
import matplotlib.ticker
import matplotlib.transforms
import numpy
import os
import pandas
import re

COLORS = PKDict(
    beam_lost="#dc3c3d",
    failed="#f47230",
    grid="#e6e6e6",
    nominal="#666666",
    recovered="#257de0",
    section="#f3f3f3",
    text="#191919",
    text_secondary="#666666",
)

#: screened penalty at or above which optimize_all.py optimizes (its default)
MIN_PENALTY = 1.0

#: (results column, y-axis label, plain-English panel title)
_COMPONENTS = (
    (
        "transmission",
        "Transmission",
        "Fraction of the beam that reaches the end of the linac",
    ),
    (
        "emit_x_ratio",
        "ε$_x$ / nominal",
        "Horizontal emittance relative to nominal (1 = no growth)",
    ),
    (
        "emit_y_ratio",
        "ε$_y$ / nominal",
        "Vertical emittance relative to nominal (1 = no growth)",
    ),
    (
        "emit_s_ratio",
        "ε$_s$ / nominal",
        "Longitudinal emittance relative to nominal (1 = no growth)",
    ),
    (
        "energy_ratio",
        "ΔE / E$_{nominal}$ [10$^{-3}$]",
        "Final beam energy error relative to nominal (0 = nominal energy)",
    ),
)

#: blue <-> red through a neutral gray midpoint
_DIVERGING = matplotlib.colors.LinearSegmentedColormap.from_list(
    "failure_diverging",
    ["#0f4a96", "#257de0", "#84b9f3", "#efefef", "#f59c9c", "#ec4647", "#a52a2b"],
)

#: 95% of a 2D Gaussian lies inside this many sigma
_ELLIPSE_SIGMA = numpy.sqrt(-2 * numpy.log(0.05))

_FREQ_RE = re.compile(
    r'^\s*"(CAV\d+)"\s*:\s*RFCAVITY,.*?\bfreq\s*=\s*([0-9.eE+-]+)\s*\*\s*(\w+)',
    re.MULTILINE | re.IGNORECASE,
)

_LENGTH_RE = re.compile(
    r'^\s*"([A-Z0-9_]+)"\s*:\s*\w+,.*?(?:,|\s)l\s*=\s*([0-9.eE+-]+)',
    re.MULTILINE | re.IGNORECASE,
)

_STAT_COMPONENTS = PKDict(
    emit_s_ratio="emit_s",
    emit_x_ratio="emit_x",
    emit_y_ratio="emit_y",
    energy_ratio="energy",
)


def load(
    study_dir,
    element_type,
    template="template.i",
    nominal_stat="nominal.stat",
    nominal_h5="nominal.h5",
):
    """Read a failure study's results.

    Returns:
        PKDict: `results` (DataFrame, one row per element), `knobs`
        (DataFrame, one row per tuned knob of each optimized failure),
        `histories` ({element: DataFrame}), plus lattice and nominal data
    """
    t = os.path.join(study_dir, template)
    rv = PKDict(
        config=failure_common.ELEMENTS[element_type],
        dir=study_dir,
        element_type=element_type,
        elements=failure_common.discover(t, element_type),
        nominal=failure_common.read_nominal(os.path.join(study_dir, nominal_stat)),
        nominal_h5=os.path.join(study_dir, nominal_h5),
        nominal_stat=failure_common.read_opal_stat(os.path.join(study_dir, nominal_stat)),
        placements=failure_common.placements(t),
        template=t,
    )
    rv.position = _centers(rv)
    rv.sections = _sections(rv)
    rv.histories = PKDict()
    rv.results = pandas.DataFrame([_result(rv, e) for e in rv.elements]).set_index(
        "element"
    )
    # metrics of runs not done yet are missing; keep the columns
    for x in ("initial", "optimal"):
        for k in ("penalty", "transmission", *_STAT_COMPONENTS):
            if f"{x}_{k}" not in rv.results:
                rv.results[f"{x}_{k}"] = numpy.nan
    rv.knobs = pandas.DataFrame(
        [k for e in rv.elements for k in _knob_rows(rv, e)],
        columns=["failed", "tuned", "attr", "delta", "lower", "upper", "at_bound"],
    )
    return rv


def plot_components(data, path=None):
    """Final transmission, emittances and energy vs failed element, uncorrected and recovered"""
    f, a = matplotlib.pyplot.subplots(
        len(_COMPONENTS), 1, figsize=(11, 2.1 * len(_COMPONENTS)), sharex=True
    )
    r = data.results
    for i, (k, label, title) in enumerate(_COMPONENTS):
        x = a[i]
        _style(x)
        _shade_sections(x, data, labels=i == 0)
        if k == "energy_ratio":
            q = r.assign(
                initial_energy_ratio=(r.initial_energy_ratio - 1) * 1e3,
                optimal_energy_ratio=(r.optimal_energy_ratio - 1) * 1e3,
            )
            x.axhline(0.0, color=COLORS.nominal, lw=1, ls="--", zorder=1)
        else:
            q = r
            x.axhline(1.0, color=COLORS.nominal, lw=1, ls="--", zorder=1, label="Nominal")
        _dumbbell(x, q, "initial_" + k, "optimal_" + k)
        x.set_ylabel(label)
        x.set_title(title, loc="left", fontsize=10, color=COLORS.text, pad=14 if i == 0 else 6)
    _legend(a[0], loc="lower right")
    a[-1].set_xlabel("Failed element position s [m]")
    f.suptitle(
        f"{data.element_type} failures: beam at the end of the linac"
        + _done_note(data),
        x=0.01,
        ha="left",
    )
    return _finish(f, path)


def plot_convergence(data, elements=None, path=None):
    """PyBOBYQA penalty per evaluation (dots) and best so far (line)"""
    e = elements or [
        x
        for x in data.results.sort_values("initial_penalty", ascending=False).index
        if x in data.histories
    ][:6]
    if not e:
        raise ValueError("no optimization histories yet")
    c = min(3, len(e))
    f, a = matplotlib.pyplot.subplots(
        (len(e) + c - 1) // c, c, figsize=(4 * c, 3 * ((len(e) + c - 1) // c)), squeeze=False
    )
    for x, n in zip(a.flat, e):
        h = data.histories[n]
        _style(x)
        x.plot(h.Iteration, h.Penalty, "o", ms=3, color=COLORS.nominal, alpha=0.6)
        x.plot(h.Iteration, h.Penalty.cummin(), color=COLORS.recovered, lw=2)
        x.set_yscale("log")
        _plain_log_ticks(x)
        x.set_title(
            f"{n}: {h.Penalty.iloc[0]:.3g} → {h.Penalty.min():.3g}"
            + ("" if data.results.done[n] else " (running)"),
            fontsize=10,
        )
        x.set_xlabel("Evaluation")
        x.set_ylabel("Penalty")
    for x in list(a.flat)[len(e) :]:
        x.set_visible(False)
    f.suptitle("Optimizer convergence: each evaluation (gray), best so far (blue)", x=0.01, ha="left")
    return _finish(f, path)


def plot_envelopes(data, element, path=None):
    """RMS size and emittance along s: nominal, failed and recovered"""
    n = data.nominal_stat
    # failed is drawn last, dashed, so it shows where the curves coincide
    r = [
        (
            "Recovered (optimized)",
            _shifted_stat(data, f"optimal_{element}") if data.results.done[element] else None,
            COLORS.recovered,
            "-",
        ),
        (
            "Failed (uncorrected)",
            _shifted_stat(data, f"initial_{element}"),
            COLORS.failed,
            "--",
        ),
    ]
    f, a = matplotlib.pyplot.subplots(3, 2, figsize=(12, 8), sharex=True)
    for i, p in enumerate(("x", "y", "s")):
        for j, (k, scale, label) in enumerate(
            (
                (f"rms_{p}", 1e3, f"rms {p} [mm]"),
                (f"emit_{p}", 1e6, f"ε$_{p}$ [mm·mrad]"),
            )
        ):
            x = a[i, j]
            _style(x)
            _mark_failure(x, data, element)
            x.plot(n.s, n[k] * scale, color=COLORS.nominal, lw=1.5, label="Nominal")
            v = [n[k] * scale]
            for l, d, c, s in r:
                if d is not None:
                    x.plot(d.s, d[k] * scale, color=c, lw=2, ls=s, label=l)
                    v.append(d[k] * scale)
            if k.startswith("emit"):
                # emittance spikes inside solenoid and cavity fields
                # (field-dependent momenta) are a few stat rows wide; scale
                # to the rolling median so they don't set the axis
                x.set_ylim(
                    0,
                    1.3
                    * max(u.rolling(15, center=True, min_periods=1).median().max() for u in v),
                )
            x.set_ylabel(label)
    a[0, 0].legend(frameon=False, fontsize=9)
    for x in a[-1]:
        x.set_xlabel("s [m]")
    f.suptitle(
        f"{element} failure: beam envelope and emittance"
        + ("" if data.results.done[element] else " (optimization not finished)")
        + "\nline: failed element; band: tuned neighbors;"
        + " emittance spikes inside elements are clipped",
        x=0.01,
        ha="left",
    )
    return _finish(f, path)


def plot_knobs(data, path=None):
    """Neighbor knob changes of each recovered failure (rows) by tuned element (columns)"""
    k = data.knobs
    if k.empty:
        raise ValueError("no finished optimizations yet")
    a = list(dict.fromkeys(k.attr))
    f, g = matplotlib.pyplot.subplots(
        1, len(a), figsize=(7 * len(a), 6.5), squeeze=False
    )
    e = data.elements
    for x, t in zip(g[0], a):
        d = k[k.attr == t]
        m = numpy.full((len(e), len(e)), numpy.nan)
        for r in d.itertuples():
            m[e.index(r.failed), e.index(r.tuned)] = r.delta
        b = PKDict(lower=d.lower.min(), upper=d.upper.max())
        # symmetric color scale keeps no change white
        v = max(-b.lower, b.upper)
        p = x.pcolormesh(
            numpy.ma.masked_invalid(m),
            cmap=_DIVERGING,
            vmin=-v,
            vmax=v,
            edgecolors="white",
            linewidth=0.3,
        )
        for s, o, n in (
            (d[d.at_bound & (d.delta > 0)], "^", f"at upper bound (+{b.upper:g})"),
            (d[d.at_bound & (d.delta < 0)], "v", f"at lower bound (−{-b.lower:g})"),
        ):
            x.plot(
                [e.index(v) + 0.5 for v in s.tuned],
                [e.index(v) + 0.5 for v in s.failed],
                o,
                ms=4.5,
                mfc="white",
                mec=COLORS.text,
                mew=0.8,
                label=n,
            )
        x.plot(
            numpy.arange(len(e)) + 0.5,
            numpy.arange(len(e)) + 0.5,
            "s",
            ms=3,
            mfc="none",
            mec=COLORS.text_secondary,
            mew=0.8,
            label="failed element",
        )
        x.set_xlim(0, len(e))
        x.set_ylim(len(e), 0)
        i = range(0, len(e), 5)
        x.set_xticks([j + 0.5 for j in i], [e[j] for j in i], rotation=90, fontsize=8)
        x.set_yticks([j + 0.5 for j in i], [e[j] for j in i], fontsize=8)
        x.set_xlabel("Tuned element")
        x.set_ylabel("Failed element")
        u = _knob_unit(data, t)
        x.set_title(f"Δ{t} {u}")
        c = f.colorbar(p, ax=x, shrink=0.8)
        c.set_label(f"Δ{t} {u} (bounds {_bounds_label(b)})")
        x.legend(frameon=False, fontsize=8, loc="upper right")
    f.suptitle(
        f"{data.element_type} failures: neighbor adjustments of the recovered solutions"
        + _done_note(data),
        x=0.01,
        ha="left",
    )
    return _finish(f, path)


def plot_phase_space(data, element, path=None):
    """95% ellipses of the final transverse and longitudinal phase spaces"""
    d = [("Nominal", data.nominal_h5, COLORS.nominal, ":")]
    if data.results.done[element]:
        d.append(
            (
                "Recovered (optimized)",
                os.path.join(data.dir, f"optimal_{element}.h5"),
                COLORS.recovered,
                "-",
            )
        )
    # failed is drawn last, dashed, so it shows where the ellipses coincide
    d.append(
        ("Failed (uncorrected)", os.path.join(data.dir, f"initial_{element}.h5"), COLORS.failed, "--")
    )
    f, a = matplotlib.pyplot.subplots(1, 3, figsize=(13, 4.2))
    for l, p, c, s in d:
        b = _final_beam(p)
        for x, (u, v) in zip(a, _phase_coordinates(b)):
            _ellipse(x, u, v, c, s, l)
    for x, (u, v) in zip(
        a,
        (
            ("x [mm]", "x' [mrad]"),
            ("y [mm]", "y' [mrad]"),
            ("z − ⟨z⟩ [mm]", "δp/p [10$^{-3}$]"),
        ),
    ):
        _style(x)
        x.set_xlabel(u)
        x.set_ylabel(v)
    f.suptitle(
        f"{element} failure: final phase space, 95% ellipses", x=0.01, ha="left"
    )
    f.tight_layout(rect=(0, 0, 1, 0.9))
    f.legend(
        *a[0].get_legend_handles_labels(),
        loc="upper right",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    return _finish(f, path)


def plot_recovery(data, path=None):
    """Penalty of each failure, uncorrected and recovered, vs position"""
    f, x = matplotlib.pyplot.subplots(figsize=(11, 4.5))
    _style(x)
    _shade_sections(x, data)
    x.axhline(MIN_PENALTY, color=COLORS.nominal, lw=1, ls="--", zorder=1)
    _dumbbell(x, data.results, "initial_penalty", "optimal_penalty", floor=1e-3)
    x.set_yscale("log")
    _plain_log_ticks(x)
    x.set_xlabel("Failed element position s [m]")
    x.set_ylabel("Penalty")
    _legend(x, loc="upper right")
    f.suptitle(
        f"{data.element_type} failures: penalty before and after recovery"
        + _done_note(data),
        x=0.01,
        ha="left",
    )
    return _finish(f, path)


def plot_severity(*datas, path=None, label_top=3):
    """Uncorrected penalty of every failure vs position; several studies
    (e.g. solenoids and cavities) share the axes. The `label_top` worst are
    labeled; failures that lose beam are marked (amounts: `summary`).
    """
    f, x = matplotlib.pyplot.subplots(figsize=(11, 4.5))
    _style(x)
    _shade_sections(x, datas[0])
    x.axhline(MIN_PENALTY, color=COLORS.nominal, lw=1, ls="--", zorder=1)
    x.text(
        0.995,
        MIN_PENALTY,
        f"optimized if ≥ {MIN_PENALTY:g}",
        transform=matplotlib.transforms.blended_transform_factory(x.transAxes, x.transData),
        ha="right",
        va="bottom",
        fontsize=8,
        color=COLORS.text_secondary,
    )
    for i, d in enumerate(datas):
        r = d.results.dropna(subset=["initial_penalty"])
        c = COLORS.failed if len(datas) == 1 else (COLORS.recovered, COLORS.failed)[i]
        x.plot(
            r.s,
            r.initial_penalty.clip(lower=1e-3),
            ("o", "D")[i],
            ms=7,
            mfc="white" if i == 0 else c,
            mec=c,
            mew=1.6,
            ls="none",
            label=f"{d.element_type} failures",
        )
        b = r[r.initial_transmission < 0.999]
        x.plot(
            b.s,
            b.initial_penalty,
            "x",
            ms=5,
            mew=1.5,
            color=COLORS.beam_lost,
            ls="none",
            label="loses beam" if i == 0 else None,
            zorder=4,
        )
        for e, v in r.sort_values("initial_penalty", ascending=False).head(label_top).iterrows():
            x.annotate(
                e,
                (v.s, v.initial_penalty),
                xytext=(5, 2),
                textcoords="offset points",
                fontsize=8,
                color=COLORS.text,
            )
    x.set_yscale("log")
    x.set_xlabel("Failed element position s [m]")
    x.set_ylabel("Penalty, uncorrected")
    _plain_log_ticks(x)
    x.legend(frameon=False, loc="upper right")
    f.suptitle(
        "Severity of single-element failures, uncorrected",
        x=0.01,
        ha="left",
    )
    return _finish(f, path)


def summary(data):
    """One row per element: penalties, beam quality before/after, knob use, status"""
    r = data.results
    rv = pandas.DataFrame(
        PKDict(
            s_m=r.s.round(2),
            status=r.status,
            penalty_failed=r.initial_penalty,
            penalty_recovered=r.optimal_penalty,
            reduction_pct=(100 * (1 - r.optimal_penalty / r.initial_penalty)).round(1),
            transmission_failed=r.initial_transmission,
            transmission_recovered=r.optimal_transmission,
            emit_x_failed=r.initial_emit_x_ratio,
            emit_x_recovered=r.optimal_emit_x_ratio,
            emit_y_failed=r.initial_emit_y_ratio,
            emit_y_recovered=r.optimal_emit_y_ratio,
            emit_s_failed=r.initial_emit_s_ratio,
            emit_s_recovered=r.optimal_emit_s_ratio,
            evals=r.evals,
        ),
        index=r.index,
    )
    k = data.knobs
    if not k.empty:
        g = k.assign(abs_delta=k.delta.abs()).groupby(["failed", "attr"])
        for (e, a), v in g:
            rv.loc[e, f"max_abs_d{a}"] = v.abs_delta.max()
            rv.loc[e, f"n_{a}_at_bound"] = int(v.at_bound.sum())
    return rv


def _bounds_label(bounds):
    """Colorbar text: ±30 for symmetric bounds, else −50/+30"""
    if numpy.isclose(-bounds.lower, bounds.upper):
        return f"±{bounds.upper:g}"
    return f"−{-bounds.lower:g}/+{bounds.upper:g}"


def _centers(data):
    """{element: center s [m]} along the full lattice"""
    with open(data.template) as f:
        l = {m.group(1).upper(): float(m.group(2)) for m in _LENGTH_RE.finditer(f.read())}
    return PKDict({e: data.placements[e] + l.get(e, 0.0) / 2 for e in data.elements})


def _done_note(data):
    r = data.results
    return f" ({int(r.done.sum())} of {int((r.status != 'below cutoff').sum())} recoveries done)"


def _dumbbell(axes, results, before, after, floor=None):
    """Hollow failed marker, filled recovered marker, connected by a gray line"""
    r = results.dropna(subset=[before])
    b = r[before] if floor is None else r[before].clip(lower=floor)
    d = r[r.done]
    a = d[after] if floor is None else d[after].clip(lower=floor)
    for s, u, v in zip(d.s, b[d.index], a):
        axes.plot([s, s], [u, v], color=COLORS.nominal, lw=1, alpha=0.6, zorder=2)
    axes.plot(
        r.s,
        b,
        "o",
        ms=7,
        mfc="white",
        mec=COLORS.failed,
        mew=1.6,
        ls="none",
        zorder=3,
        label="Failed (uncorrected)",
    )
    axes.plot(
        d.s,
        a,
        "o",
        ms=7,
        color=COLORS.recovered,
        mec="white",
        mew=1,
        ls="none",
        zorder=4,
        label="Recovered (optimized)",
    )


def _ellipse(axes, u, v, color, style, label):
    """95% covariance ellipse of points (u, v)"""
    c = numpy.cov(u, v)
    w, r = numpy.linalg.eigh(c)
    t = numpy.linspace(0, 2 * numpy.pi, 200)
    p = r @ (numpy.sqrt(numpy.maximum(w, 0))[:, None] * numpy.vstack((numpy.cos(t), numpy.sin(t))))
    axes.plot(
        numpy.mean(u) + _ELLIPSE_SIGMA * p[0],
        numpy.mean(v) + _ELLIPSE_SIGMA * p[1],
        color=color,
        ls=style,
        lw=2,
        label=label,
    )


def _final_beam(h5_path):
    """Particle arrays of the last step in an OPAL .h5"""
    with h5py.File(h5_path, "r") as f:
        s = max((k for k in f if k.startswith("Step#")), key=lambda k: int(k[5:]))
        return PKDict({k: f[s][k][:] for k in ("x", "y", "z", "px", "py", "pz")})


def _finish(figure, path):
    figure.tight_layout()
    if path:
        figure.savefig(path, dpi=150, bbox_inches="tight")
    return figure


def _knob_bounds(data, element):
    """{knob: (lower, upper)} absolute bounds the optimization of `element` used,
    or None for runs that predate bounds_<ELEM>.csv (config bounds apply)"""
    f = os.path.join(data.dir, f"bounds_{element}.csv")
    if not os.path.exists(f):
        return None
    d = pandas.read_csv(f)
    return {r.knob: (r.lower, r.upper) for r in d.itertuples()}


def _knob_rows(data, element):
    """Best-so-far knob changes of a finished optimization, with the bounds
    as signed changes in the same units"""
    if element not in data.histories or not data.results.done[element]:
        return []
    h = data.histories[element]
    b = h.loc[h.Penalty.idxmin()]
    f = _knob_bounds(data, element)
    rv = []
    for c in h.columns[2:]:
        t, a = c.rsplit("_", 1)
        k = next(x for x in data.config.knobs if x.attr == a)
        n = failure_common.nominal_value(data.template, t, a)
        s = abs(n) / 100 if k.relative else 1.0
        if f is None:
            r = abs(n) if k.relative else 1.0
            l, u = -k.lower * r, k.upper * r
        else:
            l, u = f[c][0] - n, f[c][1] - n
        d = PKDict(delta=(b[c] - n) / s, lower=l / s, upper=u / s)
        rv.append(
            PKDict(
                d,
                failed=element,
                tuned=t,
                attr=a,
                at_bound=d.delta <= 0.99 * d.lower or d.delta >= 0.99 * d.upper,
            )
        )
    return rv


def _knob_unit(data, attr):
    k = next(x for x in data.config.knobs if x.attr == attr)
    return "[%]" if k.relative else ""


def _legend(axes, loc):
    axes.legend(frameon=False, fontsize=9, loc=loc)


def _mark_failure(axes, data, element):
    """Failed element (line) and its tuned neighbors (band)"""
    n = failure_common.neighbors(data.elements, element, data.config.n_adjacent)
    p = [data.position[e] for e in n + [element]]
    axes.axvspan(min(p), max(p), color=COLORS.section, zorder=0)
    axes.axvline(data.position[element], color=COLORS.failed, lw=1, alpha=0.7, zorder=1)


def _metrics(data, run):
    """Final-beam metrics of `run` (e.g. initial_SOL005) relative to nominal"""
    p = os.path.join(data.dir, run)
    if not os.path.exists(p + ".i"):
        return PKDict()
    rv = PKDict(
        penalty=failure_common.extract_penalty(
            p + ".stat", data.nominal, failure_common.read_zstop(p + ".i")
        )
    )
    try:
        d = failure_common.read_opal_stat(p + ".stat")
    except (FileNotFoundError, ValueError):
        return rv
    if d.empty:
        return rv
    l = d.iloc[-1]
    rv.transmission = l["numParticles"] / d.iloc[0]["numParticles"]
    for k, v in _STAT_COMPONENTS.items():
        rv[k] = l[v] / data.nominal[v]
    return rv


def _phase_coordinates(beam):
    """(x, x'), (y, y'), (z, δ) in mm, mrad, mm and 1e-3"""
    p = numpy.mean(beam.pz)
    return (
        (beam.x * 1e3, beam.px / beam.pz * 1e3),
        (beam.y * 1e3, beam.py / beam.pz * 1e3),
        ((beam.z - numpy.mean(beam.z)) * 1e3, (beam.pz - p) / p * 1e3),
    )


def _plain_log_ticks(axes):
    """Log axis ticks as plain numbers (2000, 0.01) instead of 2x10^3"""
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
    axes.yaxis.set_major_formatter(f)
    axes.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _result(data, element):
    """One row of `load`'s results"""
    rv = PKDict(element=element, s=data.position[element])
    for p in ("initial", "optimal"):
        for k, v in _metrics(data, f"{p}_{element}").items():
            rv[f"{p}_{k}"] = v
    h = os.path.join(data.dir, f"optimization_history_{element}.csv")
    rv.evals = 0
    if os.path.exists(h):
        data.histories[element] = pandas.read_csv(h)
        rv.evals = len(data.histories[element])
    rv.done = _succeeded(data, element)
    if not rv.done:
        # optimal_ files of an unfinished run may be partial
        for k in list(rv):
            if k.startswith("optimal_"):
                del rv[k]
    rv.status = _status(rv)
    return rv


def _sections(data):
    """[(s_start, s_end, label)] of consecutive cavities with the same frequency"""
    with open(data.template) as f:
        t = f.read()
    v = {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"REAL\s+(\w+)\s*=\s*([0-9.eE+-]+)\s*;", t)
    }
    c = [
        (m.group(1).upper(), float(m.group(2)) * v.get(m.group(3), 1.0))
        for m in _FREQ_RE.finditer(t)
    ]
    l = {m.group(1).upper(): float(m.group(2)) for m in _LENGTH_RE.finditer(t)}
    rv = []
    s = 0.0
    for i, (e, q) in enumerate(c):
        if i + 1 < len(c) and c[i + 1][1] == q:
            continue
        x = data.placements[e] + l.get(e, 0.0)
        rv.append((s, x, f"{q:g} MHz"))
        s = x
    if rv:
        rv[-1] = (rv[-1][0], data.nominal_stat.s.iloc[-1], rv[-1][2])
    return rv


def _shade_sections(axes, data, labels=True):
    """Alternate gray bands for lattice sections, labeled at the top"""
    for i, (a, b, l) in enumerate(data.sections):
        if i % 2 == 0:
            axes.axvspan(a, b, color=COLORS.section, zorder=0)
        if labels:
            axes.text(
                (a + b) / 2,
                1.0,
                l,
                transform=matplotlib.transforms.blended_transform_factory(
                    axes.transData, axes.transAxes
                ),
                ha="center",
                va="bottom",
                fontsize=9,
                color=COLORS.text_secondary,
            )
    if data.sections:
        axes.set_xlim(-0.01 * data.sections[-1][1], data.sections[-1][1])


def _shifted_stat(data, run):
    """Stat of `run` with s on the full lattice's axis (checkpoint runs start at 0)"""
    p = os.path.join(data.dir, run)
    try:
        rv = failure_common.read_opal_stat(p + ".stat")
    except (FileNotFoundError, ValueError):
        return None
    q = failure_common.placements(p + ".i")
    e = next(iter(q))
    rv["s"] = rv.s + data.placements[e] - q[e]
    return rv


def _status(result):
    if result.done:
        return "done"
    if result.evals:
        return "running"
    if result.get("initial_penalty", 0.0) >= MIN_PENALTY:
        return "queued"
    if "initial_penalty" not in result:
        return "not screened"
    return "below cutoff"


def _succeeded(data, element):
    """True if optimize_recovery.py completed: its log ends with [Success].

    Studies run before optimize_all.py wrote logs (the cavity study) have
    none; there a final optimal_<element>.stat means done.
    """
    l = os.path.join(data.dir, f"optimize_{element}.log")
    if not os.path.exists(l):
        return os.path.exists(os.path.join(data.dir, f"optimal_{element}.stat"))
    with open(l) as f:
        return "[Success]" in f.read()


def _style(axes):
    """Recessive grid and axes"""
    for s in ("top", "right"):
        axes.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        axes.spines[s].set_color(COLORS.text_secondary)
    axes.tick_params(colors=COLORS.text_secondary, labelcolor=COLORS.text)
    axes.grid(True, axis="y", color=COLORS.grid, lw=0.8)
    axes.set_axisbelow(True)
