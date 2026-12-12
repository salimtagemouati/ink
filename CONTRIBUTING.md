# Contributing

Use a native C++20 toolchain and Python 3.10+. Start with `make test`. Keep numerical code independent of Python and ML frameworks. Optional verification packages belong only in the test environment.

* Add a regression test for each bug. For a differentiable operator include central differences, shared inputs, shape errors and a check against a simple reference.
* For model or optimizer changes run `make oracle`, `make reproduce`, `make sanitize` and `make tsan`. Explain changes to results or tolerances. Preserve loading of the bundled v1 checkpoint.
* For performance work report machine, shape, compiler, warmup, iterations, validation protocol and both training-only and end-to-end rates. Include the slower results too.
* For UI work exercise keyboard navigation, narrow screens and error recovery against a scratch `--runs` directory. Never include personal datasets, absolute machine paths, environment files or access credentials in a patch.

Follow `.clang-format` and `pyproject.toml`. Use `node --check web/app.js` when editing browser code. Keep test and benchmark outputs reproducible. A pull request should explain the behavior change, evidence, tradeoffs and any checks left unrun.
