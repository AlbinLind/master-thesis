## Robustness results --- (-10%, 40%) processing time
| Instance | Optimal | Non-robust   | MSE LR | Robust       |
|----------|:-------:|--------------|--------|--------------|
| ft06     | 55      | 0.237 (58)   | 0.0056 | 0.189 (88)   |
| ft10     | 930     | 0.090 (1201) | 0.0016 | 0.066 (1753) |
| la01     | 666     | 0.126 (666)  | 0.0002 | 0.074 (1158)  |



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
