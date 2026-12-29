# Experiment results

Values are mean +/- standard deviation over available runs. Percentages are out of 10,000 test images.

## Main conditions (2000 steps)

| Dataset | Condition | Runs | Changed (mean +/- sd) | Changed (median) | Base acc (%) | Twin acc (%) | Fixed (mean) | Broken (mean) | Unsure <0.5 (%) | Unsure <0.9 (%) | Rel weight dist (median) | Bit-identical |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST | Nothing (control) | 5 | 0.0 +/- 0.0 | 0.0 | 98.82 +/- 0.13 | 98.82 +/- 0.13 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0000 | 5/5 |
| MNIST | One pixel, by 1/255 | 15 | 22.6 +/- 6.8 | 21.0 | 98.82 +/- 0.12 | 98.83 +/- 0.12 | 10.7 | 9.5 | 33.8 | 100.0 | 0.0801 | 0/15 |
| MNIST | One starting weight, by the smallest step | 15 | 21.8 +/- 10.2 | 23.0 | 98.82 +/- 0.12 | 98.81 +/- 0.11 | 9.4 | 9.8 | 28.7 | 93.3 | 0.1030 | 0/15 |
| MNIST | Two photos swap places | 15 | 28.8 +/- 6.5 | 28.0 | 98.82 +/- 0.12 | 98.83 +/- 0.11 | 13.2 | 12.1 | 29.8 | 100.0 | 0.1684 | 0/15 |
| MNIST | One photo replaced | 15 | 23.9 +/- 7.8 | 24.0 | 98.82 +/- 0.12 | 98.81 +/- 0.13 | 9.9 | 10.8 | 28.7 | 100.0 | 0.1030 | 0/15 |
| MNIST | One label wrong | 15 | 26.2 +/- 8.1 | 24.0 | 98.82 +/- 0.12 | 98.81 +/- 0.11 | 11.4 | 11.5 | 30.4 | 100.0 | 0.1105 | 0/15 |
| MNIST | Other random seed | 5 | 116.0 +/- 15.8 | 110.0 | 98.82 +/- 0.13 | 98.81 +/- 0.16 | 53.2 | 53.4 | 10.6 | 79.4 | 2.0549 | 0/5 |
| Fashion-MNIST | Nothing (control) | 5 | 0.0 +/- 0.0 | 0.0 | 89.08 +/- 0.54 | 89.08 +/- 0.54 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0000 | 5/5 |
| Fashion-MNIST | One pixel, by 1/255 | 15 | 220.9 +/- 57.5 | 218.0 | 89.08 +/- 0.50 | 89.26 +/- 0.29 | 103.3 | 85.2 | 47.6 | 100.0 | 0.1485 | 0/15 |
| Fashion-MNIST | One starting weight, by the smallest step | 15 | 173.7 +/- 127.4 | 191.0 | 89.08 +/- 0.50 | 89.21 +/- 0.44 | 81.4 | 67.9 | 33.1 | 73.3 | 0.1855 | 0/15 |
| Fashion-MNIST | Two photos swap places | 15 | 295.3 +/- 72.1 | 293.0 | 89.08 +/- 0.50 | 89.25 +/- 0.35 | 135.3 | 117.9 | 42.9 | 100.0 | 0.4748 | 0/15 |
| Fashion-MNIST | One photo replaced | 15 | 228.9 +/- 68.3 | 210.0 | 89.08 +/- 0.50 | 89.22 +/- 0.43 | 104.0 | 89.9 | 47.2 | 100.0 | 0.2044 | 0/15 |
| Fashion-MNIST | One label wrong | 15 | 236.4 +/- 68.7 | 237.0 | 89.08 +/- 0.50 | 89.28 +/- 0.37 | 110.7 | 90.6 | 46.1 | 100.0 | 0.1877 | 0/15 |
| Fashion-MNIST | Other random seed | 5 | 700.8 +/- 87.7 | 678.0 | 89.08 +/- 0.54 | 89.63 +/- 0.25 | 334.0 | 278.6 | 26.4 | 97.2 | 1.9011 | 0/5 |

## Training length sweep (remove and bit)

| Dataset | Condition | Steps | Runs | Changed (mean +/- sd) | Base acc (%) | Twin acc (%) | Rel weight dist (median) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST | One photo replaced | 250 | 3 | 24.7 +/- 18.9 | 96.33 +/- 0.03 | 96.31 +/- 0.07 | 0.0214 |
| MNIST | One photo replaced | 500 | 3 | 29.0 +/- 1.0 | 97.55 +/- 0.34 | 97.61 +/- 0.37 | 0.0464 |
| MNIST | One photo replaced | 1000 | 3 | 22.7 +/- 5.0 | 98.49 +/- 0.19 | 98.44 +/- 0.24 | 0.0690 |
| MNIST | One photo replaced | 2000 | 3 | 25.0 +/- 6.9 | 98.75 +/- 0.12 | 98.75 +/- 0.06 | 0.1013 |
| MNIST | One photo replaced | 4000 | 3 | 31.0 +/- 15.5 | 98.91 +/- 0.21 | 99.01 +/- 0.21 | 0.1347 |
| MNIST | One photo replaced | 8000 | 3 | 23.7 +/- 7.0 | 99.04 +/- 0.06 | 99.07 +/- 0.06 | 0.1595 |
| MNIST | One starting weight, by the smallest step | 250 | 3 | 11.0 +/- 19.1 | 96.33 +/- 0.03 | 96.35 +/- 0.06 | 0.0000 |
| MNIST | One starting weight, by the smallest step | 500 | 3 | 11.0 +/- 19.1 | 97.55 +/- 0.34 | 97.57 +/- 0.30 | 0.0000 |
| MNIST | One starting weight, by the smallest step | 1000 | 3 | 13.0 +/- 22.5 | 98.49 +/- 0.19 | 98.47 +/- 0.21 | 0.0000 |
| MNIST | One starting weight, by the smallest step | 2000 | 3 | 12.0 +/- 12.0 | 98.75 +/- 0.12 | 98.72 +/- 0.09 | 0.0345 |
| MNIST | One starting weight, by the smallest step | 4000 | 3 | 18.7 +/- 19.0 | 98.91 +/- 0.21 | 98.93 +/- 0.19 | 0.0584 |
| MNIST | One starting weight, by the smallest step | 8000 | 3 | 17.3 +/- 20.5 | 99.04 +/- 0.06 | 99.07 +/- 0.08 | 0.0757 |
