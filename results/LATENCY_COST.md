# Retrieval latency and LLM cost

Eval split at k=5. Latency cells show **mean / p50 / p95 in milliseconds**.

Local stages were timed sequentially on a fixed random sample of 50 eval questions per benchmark (seed 6400), using warm indexes and one untimed warmup question on macOS arm64. Dense retrieval used PyTorch CPU. Reranking used the same MiniLM checkpoint through ONNX Runtime 1.32.0 CPU. Both used four threads.

API cells use original request timings from generation logs and decomposition traces for the same sampled questions. Requests were originally recorded during parallel runs. The total combines local stages and recorded API time question by question. It estimates pipeline latency and excludes model loading, indexing, and uninstrumented overhead.

Intermediate stages include zero time on questions that did not use them. Cost and token averages cover all 500 eval questions per benchmark. Costs are token charges at the rates encoded in the original runs, including cached responses at their original token cost.

## HotpotQA

| Stage (ms) | BM25 | Dense | Hybrid | Hybrid + rerank | Hybrid + rerank + decomposition |
|---|---:|---:|---:|---:|---:|
| BM25 retrieval | 14.80 / 13.86 / 24.37 | — | 14.65 / 13.50 / 23.00 | 14.15 / 12.85 / 22.70 | 21.52 / 18.45 / 35.72 |
| Dense query encoding | — | 9.78 / 9.70 / 10.91 | 9.52 / 9.46 / 10.70 | 9.30 / 9.18 / 10.40 | 21.08 / 19.04 / 35.84 |
| Dense ranking | — | 0.76 / 0.71 / 0.95 | 0.76 / 0.74 / 0.94 | 0.76 / 0.73 / 0.88 | 1.66 / 1.52 / 2.44 |
| Fusion and candidate merge | — | — | 0.05 / 0.04 / 0.08 | 0.05 / 0.04 / 0.07 | 0.13 / 0.11 / 0.20 |
| Intermediate rerank | — | — | — | — | 788.96 / 1026.79 / 2066.73 |
| Final rerank | — | — | — | 1120.40 / 1109.29 / 1266.16 | 2039.90 / 2045.16 / 2798.85 |
| Decomposition API | — | — | — | — | 896.43 / 871.93 / 1111.79 |
| Intermediate answer API | — | — | — | — | 712.21 / 882.90 / 1863.84 |
| Final answer API | 953.64 / 950.51 / 1099.89 | 969.95 / 950.89 / 1152.20 | 1570.34 / 996.50 / 1626.82 | 985.18 / 993.43 / 1083.46 | 969.02 / 991.93 / 1075.25 |
| Estimated total | 968.44 / 965.98 / 1109.91 | 980.49 / 962.59 / 1162.94 | 1595.33 / 1022.61 / 1649.31 | 2129.83 / 2136.57 / 2323.83 | 5450.90 / 5736.36 / 8600.30 |

| System | LLM calls/q | Input tokens/q | Output tokens/q | Decomp USD/q | Final answer USD/q | Total USD/q | Eval total USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 1.000 | 1,780.0 | 77.1 | 0.000000 | 0.002166 | 0.002166 | 1.0829 |
| Dense | 1.000 | 1,763.7 | 77.7 | 0.000000 | 0.002152 | 0.002152 | 1.0761 |
| Hybrid | 1.000 | 1,785.8 | 77.3 | 0.000000 | 0.002172 | 0.002172 | 1.0862 |
| Hybrid + rerank | 1.000 | 1,785.8 | 78.9 | 0.000000 | 0.002180 | 0.002180 | 1.0900 |
| Hybrid + rerank + decomposition | 2.690 | 4,129.9 | 196.3 | 0.002936 | 0.002175 | 0.005111 | 2.5556 |

Local timing runs reproduced 250 of 250 saved top-five system rankings.

## QASPER

| Stage (ms) | BM25 | Dense | Hybrid | Hybrid + rerank | Hybrid + rerank + decomposition |
|---|---:|---:|---:|---:|---:|
| BM25 retrieval | 15.83 / 15.54 / 24.71 | — | 16.37 / 14.31 / 25.85 | 15.74 / 14.54 / 23.27 | 22.01 / 14.81 / 68.44 |
| Dense query encoding | — | 10.00 / 9.97 / 11.38 | 10.85 / 9.91 / 10.85 | 9.65 / 9.62 / 10.94 | 11.91 / 9.93 / 24.19 |
| Dense ranking | — | 1.28 / 1.23 / 1.45 | 1.28 / 1.23 / 1.51 | 1.29 / 1.23 / 1.52 | 1.53 / 1.25 / 3.42 |
| Fusion and candidate merge | — | — | 0.05 / 0.05 / 0.07 | 0.05 / 0.05 / 0.07 | 0.08 / 0.06 / 0.16 |
| Intermediate rerank | — | — | — | — | 182.26 / 0.00 / 1391.56 |
| Final rerank | — | — | — | 1309.89 / 1267.06 / 1635.50 | 1503.51 / 1274.61 / 3006.96 |
| Decomposition API | — | — | — | — | 784.41 / 721.26 / 1035.94 |
| Intermediate answer API | — | — | — | — | 168.15 / 0.00 / 1447.56 |
| Final answer API | 1131.47 / 1026.97 / 1721.53 | 1122.91 / 1016.92 / 1759.27 | 1144.42 / 1029.11 / 1789.65 | 1296.82 / 1152.10 / 1895.60 | 1322.93 / 1183.93 / 1962.04 |
| Estimated total | 1147.31 / 1042.22 / 1737.92 | 1134.19 / 1029.25 / 1771.14 | 1172.98 / 1059.44 / 1814.07 | 2633.45 / 2555.70 / 3394.41 | 3996.79 / 3370.98 / 7872.49 |

| System | LLM calls/q | Input tokens/q | Output tokens/q | Decomp USD/q | Final answer USD/q | Total USD/q | Eval total USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| BM25 | 1.000 | 2,146.8 | 87.6 | 0.000000 | 0.002585 | 0.002585 | 1.2923 |
| Dense | 1.000 | 1,817.9 | 88.6 | 0.000000 | 0.002261 | 0.002261 | 1.1305 |
| Hybrid | 1.000 | 2,035.0 | 89.9 | 0.000000 | 0.002484 | 0.002484 | 1.2422 |
| Hybrid + rerank | 1.000 | 2,066.2 | 103.3 | 0.000000 | 0.002583 | 0.002583 | 1.2914 |
| Hybrid + rerank + decomposition | 2.122 | 3,402.2 | 164.4 | 0.001641 | 0.002583 | 0.004224 | 2.1122 |

Local timing runs reproduced 250 of 250 saved top-five system rankings.
