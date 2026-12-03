| run | mode | n | exact | class(6) | family(4) | segment(2) | top-5 | invalid % | notes |
|---|---|---|---|---|---|---|---|---|---|
| base-zeroshot | model | 515 | **0.0** | 0.0 | 0.39 | 0.58 | — | 1.94 | Qwen/Qwen3-8B / no adapter; 1.7 ex/s |
| smoke | model | 515 | **13.98** | 13.98 | 51.46 | 80.97 | — | 0.0 | Qwen/Qwen3-8B / adapters/smoke; 1.8 ex/s |
| e5-base | retrieval | 515 | **91.84** | 91.84 | 93.79 | 95.15 | 97.28 | 0.0 | intfloat/multilingual-e5-base, index = texto + similares |
| smoke3 | model | 515 | **81.36** | 81.36 | 89.51 | 92.82 | — | 0.0 | Qwen/Qwen3-8B / adapters/smoke3; 3.4 ex/s |
| e5-base | retrieval | 515 | **91.84** | 91.84 | 93.79 | 95.15 | 97.28 | 0.0 | intfloat/multilingual-e5-base, index = texto + similares |
| smoke3-real | model | 515 | **40.0** | 40.0 | 58.64 | 71.84 | — | 0.0 | Qwen/Qwen3-8B / adapters/smoke3; 1.6 ex/s |
| e5-real | retrieval | 515 | **52.43** | 52.43 | 59.81 | 69.13 | 75.34 | 0.0 | intfloat/multilingual-e5-base, index = texto + similares |
| e5-real3 | retrieval | 515 | **54.37** | 54.37 | 63.5 | 70.87 | 76.7 | 0.0 | intfloat/multilingual-e5-base, index = texto + similares |
| smoke3-real3 | model | 515 | **39.61** | 39.61 | 58.64 | 72.04 | — | 0.0 | Qwen/Qwen3-8B / adapters/smoke3; 2.3 ex/s |
| smokev3-real3 | model | 515 | **58.45** | 58.45 | 74.17 | 81.94 | — | 0.0 | Qwen/Qwen3-8B / adapters/smoke_v3; 2.8 ex/s |
| rerank-real3 | rerank-model | 515 | **73.98** | 73.98 | 80.97 | 85.83 | 76.7 | 0.0 | Qwen/Qwen3-8B / adapters/rerank; con candidatas: dentro 80.76 (n=395), fuera 51.67 (n=120); 2.1 ex/s |
| real-e5 | retrieval | 372 | **10.22** | 10.22 | 17.74 | 29.03 | 18.55 | 0.0 | intfloat/multilingual-e5-base, index = texto + similares |
| real-smoke_v3 | model | 372 | **15.59** | 15.59 | 25.54 | 39.78 | — | 0.0 | Qwen/Qwen3-8B / adapters/smoke_v3; 1.9 ex/s |
| real-rerank | rerank-model | 372 | **15.86** | 15.86 | 24.46 | 39.52 | 18.55 | 0.0 | Qwen/Qwen3-8B / adapters/rerank; con candidatas: dentro 44.93 (n=69), fuera 9.24 (n=303); 1.1 ex/s |
| real-r3-s2 | rerank-model | 218 | **14.68** | 14.68 | 30.28 | 44.5 | 81.19 | 0.0 | Qwen/Qwen3-8B / adapters/rerank; con candidatas: dentro 14.69 (n=177), fuera 14.63 (n=41); 2.3 ex/s |
