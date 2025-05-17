## Robustness results (General LR) --- (-10%, 40%) processing time
Mean Squared Error: 0.000316

| Instance | Optimal | Non-robust   | Robust       |
|----------|:-------:|--------------|--------------|
| ft06     | 55      | 0.220 (59)   | 0.20 (66)   |
| ft10     | 930     | 0.100 (1188) | 0.066 (1484) |
| la01     | 666     | 0.126 (666)  | 0.078 (1116) |
| la10     | 958     | 0.115 (958)  | 0.073 (1499) |
| la20     | 902     | 0.095 (999)  | 0.083 (1497) |


## Robustness results --- (-10%, 40%) processing time
| Instance | Optimal | Non-robust   | MSE LR | Robust       |
|----------|:-------:|--------------|--------|--------------|
| ft06     | 55      | 0.220 (59)   | 0.0056 | 0.165 (91)   |
| ft10     | 930     | 0.100 (1188) | 0.0090 | 0.078 (1336) |
| la01     | 666     | 0.126 (666)  | 0.0002 | 0.074 (1158) |
| la10     | 958     | 0.115 (958)  | 0.0003 | 0.063 (1654) |
| la20     | 902     | 0.095 (999)  | 0.0002 | 0.078 (1230) |


### FT10 schedules
Ideal schedule:

![normal schedule](./result_figs/ft10_schedule.png)

Robust schedule (28% more robust)

![roubst schedule](./result_figs/ft10_robust_schedule.png)


### LA10 schedules
Ideal schedule:

![normal schedule](./result_figs/la10_schedule.png)

Robust schedule (82% more robust)

![robust schedule](./result_figs/la10_robust_schedule.png)

### Linear Regression with all
Mean Squared Error: 0.000316

![plot with true vs predicted](./result_figs/lr_all_true_vs_pred.png)


## Robustness results --- (-40%, 40%) processing time

| Instance | Optimal | Non-robust   | MSE LR | Robust       |
|----------|:-------:|--------------|--------|--------------|
| ft06     | 55      | 0.240 (59)   | 0.0002 | 0.189 (88)   |
| ft10     | 930     | 0.10 (1186)  | 0.019  | 0.09 (1255)  |
| la01     | 666     | 0.131 (666)  | 0.0004 | 0.106 (846)  |
| la05     | 593     | 0.130 (602)  | 0.0003 | 0.113 (648)  |
| la10     | 958     | 0.115 (958)  | 0.0002 | 0.090 (1104) |
| ta01     | 1231    | 0.097 (1678) | 0.0002 | 0.091 (1907) |

> [!NOTE]
> For `ft06` with simulation (i.e. without reward model) the best robustness 
> measure found was 0.189
