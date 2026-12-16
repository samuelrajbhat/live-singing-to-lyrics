# Experiment B on shared decisions

Every method has the same 117 known and 36 unknown windows. API failures are tracked separately in all_requests.csv.

Method | Top-1 | Top-3 | Unknown rejection | Median retrieval (ms) | p95 (ms)
--- | ---: | ---: | ---: | ---: | ---:
exact | 8.5% | 8.5% | 100.0% | 0.069 | 0.129
fuzzy | 82.1% | 82.1% | 91.7% | 2.689 | 17.625
wikipedia | 35.9% | 35.9% | 100.0% | 288.929 | 562.797
gpt-6.1-sol | 90.6% | 90.6% | 91.7% | 1940.265 | 6093.775
gpt-6-luna | 85.5% | 86.3% | 91.7% | 1614.761 | 10584.602
