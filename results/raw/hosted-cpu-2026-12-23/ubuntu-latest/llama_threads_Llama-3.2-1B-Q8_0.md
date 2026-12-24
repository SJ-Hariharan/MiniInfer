| model                          |       size |     params | backend    | threads |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --: | --------------: | -------------------: |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       1 |   1 |           pp512 |         40.35 ± 0.03 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       1 |   1 |            tg32 |          6.53 ± 0.02 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       2 |   1 |           pp512 |         79.56 ± 0.14 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       2 |   1 |            tg32 |         12.68 ± 0.04 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       3 |   1 |           pp512 |         71.95 ± 0.28 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       3 |   1 |            tg32 |         15.33 ± 0.18 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       4 |   1 |           pp512 |         82.40 ± 0.09 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       4 |   1 |            tg32 |         18.10 ± 0.08 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       1 |   0 |           pp512 |         37.66 ± 0.04 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       1 |   0 |            tg32 |          6.42 ± 0.02 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       2 |   0 |           pp512 |         73.65 ± 0.61 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       2 |   0 |            tg32 |         12.50 ± 0.05 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       3 |   0 |           pp512 |         67.28 ± 0.20 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       3 |   0 |            tg32 |         15.13 ± 0.04 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       4 |   0 |           pp512 |         77.28 ± 0.26 |
| llama 1B Q8_0                  |   1.22 GiB |     1.24 B | CPU        |       4 |   0 |            tg32 |         17.84 ± 0.07 |

build: 06a0bf6 (1)
