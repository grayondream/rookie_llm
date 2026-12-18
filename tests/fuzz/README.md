# FuzzTest

Optional Google FuzzTest targets for parsing and preprocessing boundaries.

## Build and run

Requires Linux and Clang. Enable the optional target:

```bash
xmake f -m debug --with_fuzztest=y --with_libtorch=n --with_opencv=n --with_ui=n \
  --cc=clang --cxx=clang++ --ld=clang++
xmake build rookie_fuzz
xmake run rookie_fuzz
```

`rookie_fuzz` is a separate binary from `rookie_tests` and links the local
`fuzztest` package from `xmake/repo/packages/f/fuzztest`. The package builds
FuzzTest 2026-06-29 with its bundled Abseil, RE2, GoogleTest, and ANTLR
dependencies.

Unit-test mode runs each `FUZZ_TEST` with random inputs for a short time:

```bash
xmake run rookie_fuzz
```

Coverage-guided fuzzing runs until interrupted:

```bash
xmake run rookie_fuzz --fuzz=WeightFileFuzz.LoadWeightFileNeverCrashes
xmake run rookie_fuzz --fuzz=ImageFuzz.Rgb8ToTensorNeverCrashes
```

## Targets

- `WeightFileFuzz.LoadWeightFileNeverCrashes`: arbitrary bytes loaded through
  `rookie::io::WeightFile::load`.
- `ImageFuzz.Rgb8ToTensorNeverCrashes`: arbitrary RGB bytes and dimensions
  passed through `rookie::io::rgb8_to_tensor`.

The fuzz target compiles the relevant `src/` translation units directly with
Clang coverage instrumentation and AddressSanitizer so core parser branches
contribute coverage.
