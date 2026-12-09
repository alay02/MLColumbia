# FOMC events per fold (common rows)

fomc_days = FOMC statement days with at least one row flagged; rows_in_window = rows with cal_fomc_in_window_H = 1 (the 14:00 release falls in the next H minutes); rows_after_14h = rows with cal_fomc_after = 1. Statement days Jan-Jun 2021: 27 Jan, 17 Mar, 28 Apr, 16 Jun.

| horizon | fold | part | fomc_days | rows_in_window | rows_after_14h | fomc_dates |
|---|---|---|---|---|---|---|
| 5 | 1 | train | 1 | 50 | 1,176 | 2021-01-27 |
| 5 | 1 | validation | 1 | 65 | 1,601 | 2021-03-17 |
| 5 | 2 | train | 2 | 115 | 2,777 | 2021-01-27, 2021-03-17 |
| 5 | 2 | validation | 1 | 70 | 1,747 | 2021-04-28 |
| 5 | 3 | train | 3 | 185 | 4,524 | 2021-01-27, 2021-03-17, 2021-04-28 |
| 5 | 3 | validation | 0 | 0 | 0 |  |
| 5 | 4 | train | 3 | 185 | 4,524 | 2021-01-27, 2021-03-17, 2021-04-28 |
| 5 | 4 | validation | 1 | 75 | 1,725 | 2021-06-16 |
| 15 | 1 | train | 1 | 150 | 1,066 | 2021-01-27 |
| 15 | 1 | validation | 1 | 195 | 1,463 | 2021-03-17 |
| 15 | 2 | train | 2 | 345 | 2,529 | 2021-01-27, 2021-03-17 |
| 15 | 2 | validation | 1 | 210 | 1,581 | 2021-04-28 |
| 15 | 3 | train | 3 | 555 | 4,110 | 2021-01-27, 2021-03-17, 2021-04-28 |
| 15 | 3 | validation | 0 | 0 | 0 |  |
| 15 | 4 | train | 3 | 555 | 4,110 | 2021-01-27, 2021-03-17, 2021-04-28 |
| 15 | 4 | validation | 1 | 225 | 1,575 | 2021-06-16 |
| 30 | 1 | train | 1 | 300 | 901 | 2021-01-27 |
| 30 | 1 | validation | 1 | 390 | 1,253 | 2021-03-17 |
| 30 | 2 | train | 2 | 690 | 2,154 | 2021-01-27, 2021-03-17 |
| 30 | 2 | validation | 1 | 420 | 1,345 | 2021-04-28 |
| 30 | 3 | train | 3 | 1,110 | 3,499 | 2021-01-27, 2021-03-17, 2021-04-28 |
| 30 | 3 | validation | 0 | 0 | 0 |  |
| 30 | 4 | train | 3 | 1,110 | 3,499 | 2021-01-27, 2021-03-17, 2021-04-28 |
| 30 | 4 | validation | 1 | 450 | 1,350 | 2021-06-16 |
