# Contributing to BeamPropagationLab

Thank you for your interest. BeamPropagationLab is a public preview maintained by MR-AMJAD. Issues and pull requests are welcome.

## Set up

From this repository; pip fetches `opticalagent-core` from PyPI:

```
python -m pip install -e ".[figures]"
python -m unittest discover -s tests
```

## What a change needs

* **A test.** A change to a calculation needs a test against an independent result: a closed-form case, a second
  implementation in the test, or a published value with its reference.
* **Synthetic or redistributable data only.** Do not add unpublished measurements, manufacturer data sheets, lens files,
  vendor drawings or any value you may not redistribute under the MIT licence.
* **No new runtime dependency** without discussion in an issue first. The package needs numpy and opticalagent-core only, and must not import the other libraries.
* **Benchmark limits stay fixed.** Do not raise a limit in `validation/limits.json` to make a case pass. Keep the failed row and explain it.
* **Honest results.** Every number shown to a user must come from a calculation in this code, and its limits must be stated.
* Keep the existing style: plain Python, short functions, units in names (`_mm`, `_nm`), no network access.

## Pull requests

Describe what changed and why, how it was tested, and on which operating system and Python version. Keep a pull request to one
topic. Add a line to `CHANGELOG.md` under "Unreleased".

## Licence

By contributing you agree that your contribution is licensed under the MIT licence of this repository.
