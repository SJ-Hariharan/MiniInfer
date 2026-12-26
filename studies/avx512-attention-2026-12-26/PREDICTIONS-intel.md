# The same kernels on an Intel CPU: predictions, written before the run (26 December 2026)

Both deciding runs were on an AMD EPYC 9V74, but the kernels are also the default on Intel CPUs with AVX-512 VNNI. The rule for a second kind of CPU (in `studies/avx512-kernels-2026-12-26/PREDICTIONS.md`) has not been tested. The comparison with llama.cpp
has just run on an Intel Xeon 6975P-C, but it does not compare old and new code.

**Setup:** `run.sh` again, on a hosted machine whose CPU is from Intel and has AVX-512 VNNI; other machines stop at once, at most 5 tries. New in the script: `weight_bench` for `avx512vnni` and `avx512` in turn, 5 rounds, because the speed runs only have Q8_0 and
Q4_K. This is not a second chance for anything: the decisions on the EPYC stay, and this run can only remove kernels.

**Rule:**

- Attention: `new / old` for reading the prompt below 1.00 in the median, for either format: the 512-bit attention kernels go.
- Q8_0: `old / base` for reading the prompt below 1.00: its 512-bit weight kernel goes.
- Q5_K and Q6_K: `avx512 / avx512vnni` of `weight_bench` with 128 rows below 1.00 in the median: that format's 512-bit kernel goes. This is one product and not a whole model, so it is no speed claim.
- Digests that differ remove whatever causes it.

**Expected:** attention 1.20, Q8_0 `old / base` 1.50, Q5_K 1.4 and Q6_K 1.5 in `weight_bench`. Nothing goes. An Intel server core has two full 512-bit units, so the gains should be larger than on the EPYC.
