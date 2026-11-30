# GPU speed vs time since boot — mlx-community/Llama-3.1-8B-Instruct-4bit

| min since boot | probes | prefill ms/tok | decode ms | matmul TFLOPS | read GB/s | other processes' GPU share | top other GPU users |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 7.96 | 82.5 | 2.34 | 53.5 | 62% | TextInputSwitche 59%, runningboardd 2%, Notes 0% |
| 2 | 6 | 8.36 | 77.1 | 2.37 | 57.6 | 51% | TextInputSwitche 50%, runningboardd 1%, WindowServer 0% |
| 3 | 6 | 8.37 | 76.5 | 2.37 | 57.9 | 54% | TextInputSwitche 53%, runningboardd 1%, WindowServer 0% |
| 4 | 6 | 8.39 | 76.6 | 2.37 | 58.7 | 56% | TextInputSwitche 55%, runningboardd 1%, mediaanalysisd 0% |
| 5 | 6 | 8.41 | 76.7 | 2.37 | 58.3 | 56% | TextInputSwitche 55%, runningboardd 1%, Claude 0% |
| 6 | 6 | 8.38 | 76.7 | 2.36 | 59.1 | 51% | TextInputSwitche 49%, runningboardd 2%, WindowServer 0% |
| 7 | 6 | 8.36 | 76.5 | 2.37 | 58.0 | 50% | TextInputSwitche 50%, runningboardd 1%, WindowServer 0% |
| 8 | 6 | 8.39 | 76.5 | 2.37 | 58.8 | 50% | TextInputSwitche 49%, runningboardd 1%, mediaanalysisd 0% |
| 9 | 6 | 8.39 | 76.0 | 2.37 | 58.4 | 54% | TextInputSwitche 53%, runningboardd 1%, Claude 0% |
| 10 | 6 | 8.4 | 76.4 | 2.37 | 58.7 | 56% | TextInputSwitche 55%, runningboardd 1%, Claude 0% |
| 11 | 6 | 8.4 | 76.7 | 2.37 | 58.3 | 56% | TextInputSwitche 55%, runningboardd 1%, Claude 0% |
| 12 | 6 | 8.38 | 76.4 | 2.37 | 59.8 | 52% | TextInputSwitche 51%, runningboardd 1%, WindowServer 0% |
| 13 | 6 | 8.46 | 77.3 | 2.35 | 58.8 | 53% | TextInputSwitche 49%, runningboardd 2%, NotificationCent 1% |
| 14 | 6 | 8.42 | 76.6 | 2.37 | 59.0 | 52% | TextInputSwitche 51%, runningboardd 1%, WindowServer 0% |
| 15 | 6 | 8.41 | 76.7 | 2.37 | 59.2 | 52% | TextInputSwitche 51%, runningboardd 1%, WindowServer 0% |
| 16 | 6 | 8.39 | 76.2 | 2.37 | 58.9 | 56% | TextInputSwitche 55%, runningboardd 1%, Cisco Secure Cli 0% |
| 17 | 6 | 8.42 | 76.3 | 2.36 | 58.5 | 52% | TextInputSwitche 51%, runningboardd 1%, Claude 0% |
| 18 | 6 | 8.42 | 76.0 | 2.37 | 58.5 | 54% | TextInputSwitche 53%, runningboardd 1%, Claude 0% |
| 19 | 6 | 8.44 | 76.4 | 2.37 | 59.1 | 54% | TextInputSwitche 53%, runningboardd 1%, Claude 0% |
| 20 | 6 | 8.43 | 76.4 | 2.37 | 58.9 | 56% | TextInputSwitche 55%, runningboardd 1%, Claude 0% |
| 21 | 4 | 8.37 | 76.2 | 2.37 | 59.5 | 45% | TextInputSwitche 45%, runningboardd 0% |
