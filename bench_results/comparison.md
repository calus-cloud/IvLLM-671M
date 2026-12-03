| Model | Params | hellaswag | arc_easy | arc_challenge | piqa | winogrande | sciq | openbookqa | lambada_openai | Avg |
|---|---|---|---|---|---|---|---|---|---|---|
| ivllm-phase3 | 672M | 36.4 | 44.8 | 24.1 | 64.5 | 49.9 | 63.3 | 31.2 | 33.1 | 43.4 |
| gpt2-medium | 355M | 39.3 | 43.1 | 25.3 | 66.4 | 52.6 | 67.1 | 29.8 | 41.5 | 45.6 |
| pythia-410m | 410M | 40.1 | 45.7 | 23.5 | 66.9 | 52.6 | 71.4 | 28.4 | 47.3 | 47.0 |
| gpt2-large | 774M | 45.4 | 46.6 | 25.4 | 69.4 | 54.9 | 69.6 | 31.0 | 47.2 | 48.7 |
| pythia-1b | 1.0B | 47.2 | 49.2 | 26.9 | 69.7 | 52.7 | 75.8 | 31.4 | 55.8 | 51.1 |

All 0-shot, lm-eval-harness. acc_norm for all tasks except winogrande and lambada_openai (acc). Random chance: 25 (hellaswag/arc/sciq/openbookqa), 50 (piqa/winogrande).
