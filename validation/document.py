"""Write docs/VALIDATION.md from validation/results.json:  python -m validation.document"""
import json
from pathlib import Path

from .cases import CASES
from .references import clipped

HERE = Path(__file__).resolve().parent
TEXT = """# Validation

Recorded run of `python -m validation.run validation/results.json` with Python {python} and numpy {numpy}, package {package_version}.

**{passed} of {limited} limits met, {failed} not met, {without_limit} values without a limit.** Everything here is a comparison of calculations. Nothing was measured.

## How it was done

* References: `validation/references.py`. Closed forms and Gauss-Legendre or trapezium integrals, written separately. The file imports neither this package nor
  opticalagent-core and uses no FFT.
* Limits: `validation/limits.json`, with a reason for each. They were written before the first development run and no limit was raised afterwards.
  SHA-256 of the file: `{limits_sha256}`.
* During development the first run met 89 of 100 limits. What changed after it:
  * set-ups of the benchmark itself: output window wider than the period of the sum (V01, 6 rows), window too small for an exact round trip (V08, 2 rows), a bad
    setting that happened to give the right axis value (V11, 1 row);
  * the package: a check of the resolution of the *result* was missing (V11, 1 row; now RESOLUTION after every propagation);
  * a real limitation: power summed behind a coarse aperture (V06, 1 row). It stays failed. The new value `covered_area_w` was added with its own limit.
    A separate study, [APERTURES.md](APERTURES.md), compares other methods; it changes neither the method nor the limit of V06.
* A unit test found one more error before the recorded run: the band limit removed evanescent components at once, instead of letting them decay. It is corrected. No
  case of this benchmark covers it, because the light travels far more than one wavelength; case X03 of the [extended benchmark](VALIDATION_EXTENDED.md)
  and the [near-field benchmark](NEAR_FIELD.md) do.
* V17 was added later, together with the correction of `width_at`. Its limit was fixed before its first run. The uncorrected function misses it in 6 of 9 rows. The
  other limits are unchanged.
* Package and benchmark have the same author, so this is not an external validation.

## Failed rows

{failures}

## Largest error of each quantity

Errors are relative unless the quantity says otherwise. "status" is the worst status that the checks gave to these fields.

| case | quantity | rows | largest error | limit | result | status |
|---|---|---|---|---|---|---|
{table}

V11 tests the checks: a bad setting passes if its error is at least 5 % *and* it is called unreliable; the corrected setting passes if its error is at most 0.1 % and it is not
called unreliable. V10 needs an observed order of at least 1.

## Deliberately bad settings (V11)

| problem | error, bad | failed checks | error, corrected |
|---|---|---|---|
{bad}

## Grid refinement (V10)

Axis intensity 90 mm behind a hole of 0.5 mm radius, 633 nm, window 2.5 mm, against the exact Rayleigh-Sommerfeld value.

| samples | relative error |
|---|---|
{refine}

The error does not fall smoothly. At the finest grids the window dominates: with the same sample distance and a wider padded window it changes from +1.4e-3 to
-0.8e-3. Without the band limit it would be 3.4e-2.

## Values without a limit

| case | what | value | reference | difference |
|---|---|---|---|---|
{free}

The first-order radius of a clipped beam is listed to show where first-order optics stops being valid.

## Not done

* Comparison with a commercial physical-optics program. `python -m validation.external_comparison write readings.csv` prepares three cases for it.
* Comparison with a measurement.
* The complete list of all rows is in `validation/results.json`.
"""


def summed_and_integrated(d):
    """Two different numbers for the failed rows of V06.  The second one is information and has no influence on the first."""
    extra = json.loads((HERE / "aperture_results.json").read_text(encoding="utf-8"))["rows"]
    lines = []
    for r in d["rows"]:
        if r["id"] == "V06" and r["passed"] is False:
            q = next(x for x in extra if x["id"] == "A01" and x["method"] == "quadrature" and x["case"].endswith(r["case"]))
            lines += ["", "Two numbers belong to this row and must not be mixed:", "",
                      f"* *Power of the masked samples*, which is what V06 tests: {r['value']:.6f}, relative error {r['error']:.2e}, above the limit. **The row is failed.**",
                      f"* *Integral over the circle in front of the opening*, `clipped_power`: {q['value']:.6f}, relative error {abs(q['value'] / clipped(0.5, 1) - 1):.0e}. It is another quantity from another field "
                      "and does not repair the sampled field behind the opening. It does not change the result of V06."]
    return lines


def main():
    d = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    order, groups = ("ok", "caution", "unreliable"), {}
    for r in d["rows"]:
        if r["passed"] is not None:
            groups.setdefault((r["id"], r["quantity"]), []).append(r)
    table = []
    for (k, q), rows in groups.items():
        st = max((r["status"] for r in rows if r.get("status")), key=order.index, default="")
        e = [r["error"] for r in rows]
        text = f"{min(e):.2g} (smallest)" if q in ("bad setting", "observed order") else f"{max(e):.1e}"
        bad = sum(not r["passed"] for r in rows)
        table.append(f"| {k} {CASES[k][0]} | {q} | {len(rows)} | {text} | {rows[0]['limit']:g} | {'pass' if not bad else f'**{bad} failed**'} | {st} |")
    v11 = [r for r in d["rows"] if r["id"] == "V11"]
    bad = [f"| {a['case']} | {100 * a['error']:.0f} % | {', '.join(a['codes'])} | {100 * b['error']:.2g} % |" for a, b in zip(v11[::2], v11[1::2])]
    refine = [f"| {r['case'][4:]} | {r['error']:.1e} |" for r in d["rows"] if r["id"] == "V10" and r["case"].startswith("N")]
    free = [f"| {r['id']} | {r['quantity'].replace(' (no limit)', '')}, {r['case']} | {r['value']:.4g} | {r['reference']:.4g} | {r['error']:.1e} |" for r in d["rows"] if r["passed"] is None and r["id"] != "V10"]
    fails = [f"* {r['id']} {CASES[r['id']][0]}, {r['quantity']}, {r['case']}: {r['value']:.5f} against {r['reference']:.5f}, error {r['error']:.2e}, limit {r['limit']:g}, status {r['status']}. "
             "The beam is cut at half its radius with 50 samples per aperture radius." for r in d["rows"] if r["passed"] is False]
    fails += summed_and_integrated(d)
    j = "\n".join
    out = TEXT.format(**{k: v for k, v in d.items() if k != "rows"}, limited=d["passed"] + d["failed"], failures=j(fails), table=j(table), bad=j(bad), refine=j(refine), free=j(free))
    (HERE.parent / "docs/VALIDATION.md").write_text(out, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
