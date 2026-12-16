# Test performance

Method | Known n | Top-1 | Top-3 | Unknown n | Rejection | Retrieval p50 (ms) | p95 (ms) | Errors
--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---:
Exact | 120 | 8.3% | 8.3% | 36 | 100.0% | 0.069 | 0.129 | 0
Fuzzy | 120 | 81.7% | 81.7% | 36 | 91.7% | 2.732 | 17.607 | 0
Wikipedia | 120 | 35.8% | 35.8% | 36 | 100.0% | 288.929 | 562.797 | 0
UMN reranking | 20 | 90.0% | 90.0% | 5 | 100.0% | 3150.838 | 12788.326 | 131

Valid predictions include abstentions. Errors are excluded. Cached remote lookups do not enter retrieval timings.

## Paired top-1 differences

- fuzzy minus exact over 120 clips. Difference +73.3 percentage points, 95% song bootstrap interval [+64.2, +81.7].
- wikipedia minus exact over 120 clips. Difference +27.5 percentage points, 95% song bootstrap interval [+13.3, +42.5].
- llm minus fuzzy over 20 clips. Difference +10.0 percentage points, 95% song bootstrap interval [+0.0, +23.8].
