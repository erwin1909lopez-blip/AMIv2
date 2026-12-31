# AMI EXP-06: Patrones de Comunicación y Coste de Coordinación

| Bots | Patrón | Latencia (ms) | Bytes Transmitidos | MB |
|---:|---|---:|---:|---:|
| 10 | direct | 25.126 | 260,315 | 0.25 |
| 10 | async_queue | 0.288 | 120,190 | 0.11 |
| 10 | pubsub | 0.227 | 120,190 | 0.11 |
| 10 | shared_memory | 0.141 | 72,640 | 0.07 |
| 10 | hierarchical | 0.462 | 192,190 | 0.18 |
| 50 | direct | 123.305 | 1,301,186 | 1.24 |
| 50 | async_queue | 0.591 | 600,950 | 0.57 |
| 50 | pubsub | 0.625 | 600,950 | 0.57 |
| 50 | shared_memory | 0.187 | 363,200 | 0.35 |
| 50 | hierarchical | 0.470 | 672,950 | 0.64 |
| 100 | direct | 253.682 | 2,601,962 | 2.48 |
| 100 | async_queue | 0.737 | 1,201,900 | 1.15 |
| 100 | pubsub | 1.242 | 1,201,900 | 1.15 |
| 100 | shared_memory | 0.818 | 726,400 | 0.69 |
| 100 | hierarchical | 0.671 | 1,273,900 | 1.21 |
| 250 | direct | 651.300 | 6,504,636 | 6.20 |
| 250 | async_queue | 1.511 | 3,004,750 | 2.87 |
| 250 | pubsub | 2.935 | 3,004,750 | 2.87 |
| 250 | shared_memory | 1.795 | 1,816,000 | 1.73 |
| 250 | hierarchical | 1.139 | 3,076,750 | 2.93 |
| 500 | direct | 1270.836 | 13,008,995 | 12.41 |
| 500 | async_queue | 3.116 | 6,009,500 | 5.73 |
| 500 | pubsub | 4.987 | 6,009,500 | 5.73 |
| 500 | shared_memory | 3.460 | 3,632,000 | 3.46 |
| 500 | hierarchical | 2.010 | 6,081,500 | 5.80 |