| run | seeds | test acc (%) | hidden spikes / neuron / step | MACs / image | ACs / image | energy / image (nJ) | vs ANN |
|---|---|---|---|---|---|---|---|
| snn_direct_T5 | 3 | 98.11 ± 0.12 | 0.436 | 789k | 22k | 3649 | 1.00x |
| snn_direct_T10 | 3 | 98.22 ± 0.02 | 0.343 | 794k | 34k | 3684 | 1.01x |
| snn_direct_T25 | 3 | 98.19 ± 0.07 | 0.223 | 809k | 56k | 3773 | 1.03x |
| snn_direct_T50 | 3 | 98.24 ± 0.12 | 0.200 | 834k | 100k | 3928 | 1.08x |
| ann | 3 | 98.21 ± 0.09 | - | 794k | 0k | 3652 | 1.00x |
| snn_rate_T25 | 3 | 98.27 ± 0.07 | 0.230 | 25k | 2655k | 2506 | 0.69x |
