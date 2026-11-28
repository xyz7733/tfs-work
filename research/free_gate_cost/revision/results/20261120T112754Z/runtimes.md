# Certificate runtimes

Host: Intel(R) Xeon(R) Platinum 8269CY CPU @ 2.50GHz, 8 logical CPUs, Python 3.14.10, python-flint 0.9.0

## Replay (seconds, single thread)

| curve | three-point | fixed dict. joint 1/2/5 % | fixed dict. scalars (sum) | scalar proofs | free witness |
|---|---|---|---|---|---|
| uiuc_01 | 0.0071 | 0.97/1.10/1.12 | 3.18 | 0.30 | - |
| uiuc_02 | 0.0074 | 2.05/0.98/1.00 | 3.83 | 0.50 | 0.48 (53 leaves)
| uiuc_03 | 0.0062 | 1.57/1.26/0.89 | 3.53 | 1.02 | - |
| uiuc_04 | 0.0061 | 2.03/1.42/0.91 | 4.98 | 0.60 | 2.00 (218 leaves)
| uiuc_05 | 0.0078 | 1.19/0.99/0.78 | 3.55 | 0.57 | - |
| uiuc_06 | 0.0066 | 1.09/1.10/0.87 | 3.82 | 0.50 | - |

## Generation from scratch (seconds, single thread)

| task | seconds | detail |
|---|---|---|
| ('cover', 'uiuc_03_ancf_9x5_0887od_6010', 0, '0.01') | 6.48 | 998 rectangles, check 0.42 s |
| ('cover', 'uiuc_04_apc29ff_9x5_kt1026_4007', 0, '0.02') | 3.70 | 524 rectangles, check 0.23 s |
| ('cover', 'uiuc_04_apc29ff_9x5_kt1026_4007', 1, '0.01') | 1.20 | 136 rectangles, check 0.03 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.01', 'joint') | 1.97 | L=U=3 (agrees); archived 0.50 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.01', 'power') | 1.25 | L=U=3 (agrees); archived 0.34 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.01', 'thrust') | 1.26 | L=U=3 (agrees); archived 0.31 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.02', 'joint') | 1.85 | L=U=3 (agrees); archived 0.50 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.02', 'power') | 1.23 | L=U=3 (agrees); archived 0.31 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.02', 'thrust') | 1.16 | L=U=3 (agrees); archived 0.31 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.05', 'joint') | 2.25 | L=U=3 (agrees); archived 0.58 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.05', 'power') | 0.55 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_01_ancf_9x5_0884od_4018', '0.05', 'thrust') | 0.52 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.01', 'joint') | 4.10 | L=U=4 (agrees); archived 0.94 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.01', 'power') | 1.42 | L=U=3 (agrees); archived 0.39 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.01', 'thrust') | 4.41 | L=U=3 (agrees); archived 1.08 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.02', 'joint') | 1.81 | L=U=3 (agrees); archived 0.45 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.02', 'power') | 1.39 | L=U=3 (agrees); archived 0.33 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.02', 'thrust') | 1.21 | L=U=3 (agrees); archived 0.31 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.05', 'joint') | 1.67 | L=U=3 (agrees); archived 0.39 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.05', 'power') | 0.67 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_02_ancf_9x5_0885od_5031', '0.05', 'thrust') | 1.08 | L=U=3 (agrees); archived 0.28 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.01', 'joint') | 4.15 | L=U=3 (agrees); archived 1.00 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.01', 'power') | 1.65 | L=U=3 (agrees); archived 0.36 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.01', 'thrust') | 2.03 | L=U=3 (agrees); archived 0.52 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.02', 'joint') | 2.74 | L=U=3 (agrees); archived 0.74 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.02', 'power') | 0.90 | L=U=2 (agrees); archived 0.20 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.02', 'thrust') | 1.31 | L=U=3 (agrees); archived 0.34 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.05', 'joint') | 1.70 | L=U=3 (agrees); archived 0.41 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.05', 'power') | 0.69 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_03_ancf_9x5_0887od_6010', '0.05', 'thrust') | 0.64 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.01', 'joint') | 4.19 | L=U=4 (agrees); archived 0.95 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.01', 'power') | 1.59 | L=U=3 (agrees); archived 0.39 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.01', 'thrust') | 1.58 | L=U=3 (agrees); archived 0.39 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.02', 'joint') | 2.57 | L=U=3 (agrees); archived 0.66 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.02', 'power') | 1.25 | L=U=3 (agrees); archived 0.34 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.02', 'thrust') | 1.56 | L=U=3 (agrees); archived 0.42 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.05', 'joint') | 1.66 | L=U=3 (agrees); archived 0.41 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.05', 'power') | 1.11 | L=U=3 (agrees); archived 0.28 s |
| ('fixed', 'uiuc_04_apc29ff_9x5_kt1026_4007', '0.05', 'thrust') | 3.94 | L=U=2 (agrees); archived 0.92 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.01', 'joint') | 2.42 | L=U=3 (agrees); archived 0.56 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.01', 'power') | 0.89 | L=U=2 (agrees); archived 0.20 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.01', 'thrust') | 2.81 | L=U=3 (agrees); archived 0.67 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.02', 'joint') | 1.70 | L=U=3 (agrees); archived 0.41 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.02', 'power') | 0.69 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.02', 'thrust') | 3.08 | L=U=2 (agrees); archived 0.67 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.05', 'joint') | 1.75 | L=U=2 (agrees); archived 0.41 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.05', 'power') | 0.57 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_05_apc29ff_9x5_kt1029_6014', '0.05', 'thrust') | 0.57 | L=U=2 (agrees); archived 0.16 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.01', 'joint') | 1.93 | L=U=3 (agrees); archived 0.48 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.01', 'power') | 1.43 | L=U=3 (agrees); archived 0.36 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.01', 'thrust') | 1.43 | L=U=3 (agrees); archived 0.36 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.02', 'joint') | 2.04 | L=U=3 (agrees); archived 0.47 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.02', 'power') | 1.19 | L=U=3 (agrees); archived 0.28 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.02', 'thrust') | 1.51 | L=U=3 (agrees); archived 0.34 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.05', 'joint') | 1.60 | L=U=3 (agrees); archived 0.38 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.05', 'power') | 1.01 | L=U=3 (agrees); archived 0.26 s |
| ('fixed', 'uiuc_06_apc29ff_9x5_kt1031_6917', '0.05', 'thrust') | 0.53 | L=U=2 (agrees); archived 0.14 s |
| ('free_witness', 'uiuc_02_ancf_9x5_0885od_5031') | 0.76 | CERTIFIED, 38 leaves |
| ('free_witness', 'uiuc_04_apc29ff_9x5_kt1026_4007') | 1.59 | CERTIFIED, 88 leaves |
