"""Write docs/NEAR_FIELD.md and docs/APERTURES.md from the recorded results:  python -m validation.document_studies"""
import json
from pathlib import Path

from .nearfield import CASES

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent / "docs"

NEAR = """# Near field and conventions

Recorded run of `python -m validation.nearfield validation/nearfield_results.json` with Python {python}, numpy {numpy}, package {package}.

**{passed} of {limited} limits met.** Comparison of calculations; nothing was measured. Package and benchmark have the same author.

The limits in `validation/nearfield_limits.json` were written before the first run and not changed (SHA-256 `{limits_sha256}`). The references are closed forms for gratings and,
for small spots, the first Rayleigh-Sommerfeld integral. That integral adds spherical waves, so it never separates propagating from decaying light and uses no Fourier transform.

**The error this benchmark is about.** Version 0.1.0 was never published. It left the common phase exp(ikz) out for propagating components but kept it, by omission, in decaying ones.
The amplitude ratio of a decaying to a propagating component was therefore wrong by |exp(-ikz) - 1| times the decayed amplitude. The same benchmark with the
old propagation meets 59 of 74 limits:

| quantity | old, largest error | now, largest error |
|---|---|---|
| complex ratio of two grating orders | 9.1e-1 | {ratio:.1e} |
| field of a spot of 0.2 to 1 wavelengths radius, relative to its largest value | 4.4e-1 | {spot:.1e} |

The amplitudes alone were right, so a test of the decay did not notice it. Beams with a radius of several wavelengths or more are not affected.

| case | quantity | rows met | largest error | limit |
|---|---|---|---|---|
{table}

## What was checked

* **Many oblique orders at once** (scope study, `python -m validation.scope`, package {scope_package}). Eight orders with positive and negative directions, up to near the largest frequency of the grid, propagating and decaying ones mixed, for
  the indices 1, 1.33, 1.5 and 2.4, an even and an odd grid with unequal steps, and distances from 0 to 40 wavelengths. Largest error of a complex ratio to the undiffracted order: {oblique:.0e}, limit 1e-9. At distance zero
  the field is returned unchanged. The share of decaying light in the check EVANESCENT agrees with the exact share within {share:.0e}; {flagged} of {moved} moved fields are marked *unreliable* for it, although the scalar solution is right.
* **Phase and decay (N01).** Six periods from 3 to 0.5 wavelengths, three distances. A component below the wavelength must decay by exp(-kz√(λ²/p² - 1)) and must not get a phase of its own.
* **Small spots (N02).** Radii 0.2, 0.4 and 1 wavelength, distances 0.05 to 3 wavelengths.
* **Index and wavelength (N04).** `wavelength_nm` is the vacuum wavelength. A period of 0.9 vacuum wavelengths decays in vacuum and propagates at n = 1.5. Vacuum wavelengths 400 to 1550 nm.
* **Backward steps (N05).** What propagates is restored to rounding. What has decayed is not restored: a backward step removes it, so half of the modulation amplitude of the example is missing and the
  field is marked *unreliable*. This is a limit of the method, not an error that a finer grid removes.
* **Power (N06).** With decaying light the sum of |u|² falls with the distance. This is not absorption: decaying light carries no power along z in this medium. The recorded power step equals the loss.
* **Padding, band limit, sampling (N07).** Sixteen settings. Each one either has an error below 1e-3 or is not called *ok*.

## Convergence (N03)

Spot of 0.4 wavelengths radius. Left: 0.2 wavelengths behind it, window 32 wavelengths. Right: 1 wavelength behind it, 16 samples per wavelength.

| samples | sample distance (wavelengths) | error | | window (wavelengths) | error, band limit on | error, band limit off |
|---|---|---|---|---|---|---|
{converge}

The sample distance must be below half a wavelength; then the window decides. The error falls about as 1 / window², because light at grazing angles leaves every finite window.

## Reading the status

The check EVANESCENT marks every field with more than 1 % decaying light as *unreliable*, also a forward step that is numerically exact, as most rows above are. This is meant as a warning about the model:
such light needs vector theory near real structures, and it is lost in a backward step. It says nothing about the sampling.
"""

APER = """# Power behind a circular opening

Recorded run of `python -m validation.aperture validation/aperture_results.json` with Python {python}, numpy {numpy}, package {package}.

**V06 of the main benchmark stays a failed row.** Its method, its limit of {V06_limit:g} and its result are unchanged. This study compares its method with others and describes the new function
`clipped_power`. Its own limits were written before the first run and not changed (SHA-256 `{limits_sha256}`).

## Why the sum is low

A cell on the rim is open to a share c. For diffraction the FIELD must be weighted with c. The summed power then contains c², but the true power contains c. A weight of c^(1/2) gives the right power and a
wrong diffracted field. Opening or closing whole cells is a compromise that depends on how the circle happens to meet the grid. Largest errors for 21 hole radii from 0.3 to 0.5 mm (grid of V06, axis
intensity 300 mm behind the hole):

| weight of the field | error of the power | error of the axis intensity |
|---|---|---|
{weights}

So the field stays as it is, and the power is calculated separately from the field in front of the opening.

## Methods, on the grid and beam of V06

| method | {heads} | below {V06_limit:g} in all three |
|---|---|---|---|---|
{v06}

*summed* is V06. *weights 12x12* is `covered_area_w` of the power step. *coverage* uses the open share in closed form. *supersampled* interpolates the field to a finer grid first. *quadrature* is
`clipped_power(field, radius)`: Gauss-Legendre rule in the radius, equal steps in the angle, intensity between the samples from polynomials of degree 7.

## Convergence

Gaussian beam, opening of half the beam radius, relative error:

| samples per beam radius | summed | weights 12x12 | coverage | supersampled 4x | quadrature |
|---|---|---|---|---|---|
{converge}

The sum converges with first order, the open shares with second order. The numbers of the 12 x 12 weights scatter because their own error of the area can cancel the rest. The quadrature reaches rounding.

## Time and memory

One desktop computer that was also busy with other work, opening of half the beam radius, window of six beam radii. Memory is the largest amount that Python allocated during the call, without the field itself.

| samples | method | error | time (s) | memory (MiB) |
|---|---|---|---|---|
{cost}

Supersampling costs most and helps least: it divides the first-order error by the factor only.

## Other beams

Quadrature: beside the axis (three distances), elliptical beam, diverging beam: {others}. Largest error {worst:.1e}, limit 1e-6.

## The error estimate, and where it fails

`clipped_power` compares with polynomials of degree 3 and with half the nodes. {est_met} of {est_all} rows meet the rule "error below estimate, or status not *ok*".

* **Missed and kept:** {missed}. The relative error is {me:.1e}, {ratio:.1f} times the estimate. The row, its reference and its limit are unchanged; the reason is in the next section.
* The estimate covers the integration over the circle and nothing else: not the sampling, window or propagation of the field, and not the theory behind it. It is not a bound.
* Fields with a sharp edge near the circle: the estimate was up to {edge:.1f} times too small. Where it was too small, the status was *caution*. Give the field in front of all openings instead.

| field in front of the circle | error | estimate | status |
|---|---|---|---|
{edges}

The first version of the estimate took the difference of the two integrals. It called all three fields with an edge at or just outside the circle *ok*. It was replaced by the integral of the absolute difference before
the recorded run.

## Why the diverging beam is missed

Earlier texts named the propagation or its sampling as the cause. That was wrong. The scope study (`python -m validation.scope`, package {scope_package}, limits in `validation/scope_limits.json`)
compares the same power with a second reference: a sum over plane waves with the exact square root, by quadrature, without a Fourier transform and without this package.

| calculation | relative difference to the paraxial closed form (reference of the row) | relative difference to a reference of the same theory |
|---|---|---|
{theories}

The row uses `angular_spectrum`, which is exact scalar propagation, and compares it with the Gaussian-beam formula, which is paraxial. For a waist of 0.1 mm after 250 mm the two theories differ by {gap:.2e}
in this power. A finer grid or a wider window does not change that, and no estimate made from grids can show it. Compare `fresnel` with paraxial formulas and `angular_spectrum` with exact ones.

## Nested grids: `refine_clipped_power`

An optional diagnostic. It repeats source, propagation and integration with half the sample distance, with twice the window and with both, and lists three changes separately: integration, sampling
and window. It says *converged* or *unresolved*, gives the reasons, keeps the results of all grids and judges in `field_for_propagation` whether the complex field may be used for a further step.

| case | error of the power | status | error of the field | field for a further step |
|---|---|---|---|---|
{nested}

References: exact plane-wave sum for the angular spectrum, closed forms for Fresnel; the error of the field is given where a closed form of the field exists. No result called *converged* was wrong by more
than {tol:g} and no field called *ok* by more than {ftol:g}, in these {cases} calculations. This is evidence for these cases, not a bound. A difference that is the same on all grids stays invisible, such as the one above.

## Limits of `clipped_power`

* Circular openings inside the window only. For rectangles use `covered_area_w`, where the open share is exact.
* Smooth intensity at the circle.
* It returns a power. The field behind the opening and its summed power do not change.
"""


def scope(key, quantity=None):
    d = json.loads((HERE / "scope_results.json").read_text(encoding="utf-8"))
    return d["package"], [r for r in d["rows"] if r["id"] == key and quantity in (None, r["quantity"])]


def near():
    d = json.loads((HERE / "nearfield_results.json").read_text(encoding="utf-8"))
    rows, table = d["rows"], []
    for key, (title, _) in CASES.items():
        for q in dict.fromkeys(r["quantity"] for r in rows if r["id"] == key and r["passed"] is not None):
            p = [r for r in rows if r["id"] == key and r["quantity"] == q]
            e = f"{max(r['error'] for r in p):.1e}" if key != "N07" else f"{max(r['error'] for r in p if r['status'] == 'ok'):.1e} of those called ok"
            table.append(f"| {key} {title} | {q} | {sum(r['passed'] for r in p)}/{len(p)} | {e} | {p[0]['limit']:g} |")
    n3 = [r for r in rows if r["id"] == "N03"]
    left, right = [r for r in n3 if r["quantity"] != "window"], [r for r in n3 if r["quantity"] == "window"]
    lines = []
    for a, on, off in zip(left, right[::2], right[1::2]):
        n = int(a["case"].split()[0])
        lines.append(f"| {n} | {32 / n:g} | {a['error']:.1e} | | {on['case'].split()[1]} | {on['error']:.1e} | {off['error']:.1e} |")
    big = lambda q: max(r["error"] for r in rows if r["quantity"] == q)
    version, oblique = scope("S01")
    share = [r for r in oblique if r["quantity"].startswith("share")]
    (DOCS / "NEAR_FIELD.md").write_text(NEAR.format(**{k: v for k, v in d.items() if k != "rows"}, passed=sum(r["passed"] is True for r in rows), limited=sum(r["passed"] is not None for r in rows),
                                                   ratio=big("complex ratio of two orders"), spot=big("field of a spot near the wavelength"),
                                                   scope_package=version, oblique=max(r["error"] for r in oblique if r["quantity"].startswith("complex")), share=max(r["error"] for r in share),
                                                   flagged=sum(r["status"] == "unreliable" for r in share), moved=len(share), table="\n".join(table), converge="\n".join(lines)), encoding="utf-8", newline="\n")


def apertures():
    d = json.loads((HERE / "aperture_results.json").read_text(encoding="utf-8"))
    rows = d["rows"]
    pick = lambda i, m=None: [r for r in rows if r["id"] == i and (m is None or r["method"] == m)]
    first = pick("A01")
    methods = list(dict.fromkeys(r["method"] for r in first))
    v06 = [f"| {m} | " + " | ".join(f"{r['error']:.1e}" for r in pick("A01", m)) + f" | {'yes' if all(r['meets_V06_limit'] for r in pick('A01', m)) else '**no**'} |" for m in methods]
    conv = []
    for c in dict.fromkeys(r["case"] for r in pick("A02") if "0.5 w" in r["case"]):
        e = {r["method"]: f"{r['error']:.1e}" for r in pick("A02") if r["case"] == c}
        conv.append(f"| {c.split()[0]} | " + " | ".join(e.get(m, "not run") for m in ("summed", "weights 12x12", "coverage", "supersampled 4x", "quadrature")) + " |")
    other = [r for i in ("A03", "A04", "A05") for r in pick(i, "quadrature")]
    est = pick("A06") + pick("A07")
    miss = [r for r in est if not r["passed"]]
    version, causes = scope("S02")
    part = lambda q: {r["case"]: r for r in causes if r["quantity"] == q}
    para, same = part("power against the paraxial closed form"), part("power against a reference of the same theory")
    power, field = ({r["case"]: r for r in scope("S03", q)[1]} for q in ("power called converged", "field called ok for propagation"))
    nested = [f"| {c} | {r['error']:.1e} | {r['status']} | " + (f"{field[c]['error']:.1e} | {field[c]['status']} |" if c in field else "- | - |") for c, r in power.items()]
    (DOCS / "APERTURES.md").write_text(APER.format(
        **{k: d[k] for k in ("python", "numpy", "package", "limits_sha256", "V06_limit")},
        weights="\n".join(f"| {r['weight']} | {100 * r['largest power error']:.2f} % | {100 * r['largest axis intensity error']:.2f} % |" for r in d["field_weights"]),
        heads=" | ".join(r["case"].split(", ")[1] for r in pick("A01", "summed")), v06="\n".join(v06), converge="\n".join(conv),
        cost="\n".join(f"| {r['samples']} | {r['method']} | {r['error']:.1e} | {r['seconds']:.3f} | {r['peak_MiB']:.0f} |" for r in d["cost"]),
        others=f"{sum(r['passed'] for r in other)} of {len(other)} limits met", worst=max(r["error"] for r in other), est_met=len(est) - len(miss), est_all=len(est),
        missed="; ".join(r["case"] for r in miss), ratio=max(r["error"] for r in miss), scope_package=version, gap=part("exact against paraxial theory")["diverging beam"]["error"],
        theories="\n".join(f"| {c} | {r['error']:.1e} | {same[c]['error']:.1e} |" for c, r in para.items()), nested="\n".join(nested), cases=len(power),
        tol=next(iter(power.values()))["limit"], ftol=next(iter(field.values()))["limit"], me=max(next(q["error"] for q in rows if q["case"] == r["case"] and q["method"] == "quadrature") for r in miss),
        edge=max(r["error"] for r in pick("A07")), edges="\n".join(f"| {r['case']} | {r['value']:.1e} | {r['reference']:.1e} | {r['status']} |" for r in pick("A07"))), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    near()
    apertures()
