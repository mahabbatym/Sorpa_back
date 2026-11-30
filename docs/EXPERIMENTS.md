# Өлшеу журналы

Әр тәжірибеде бірдей workload пен seed қолданып, екі нұсқаның нәтижесін салыстыру қажет. GPU-дағы тексерулер Day 2-ден басталады. Өлшем алынғанда hardware, software нұсқалары мен run каталогы бірге жазылады.

| Hypothesis | How tested | Measured result | Conclusion |
|---|---|---|---|
| Бірнеше адаптерді ортақ forward/backward арқылы өткізу tiny throughput-ын өсіреді | Бір адаптерлік және ортақ қадаммен tiny сценарийдегі SLA job/GPU-сағ, peak VRAM және quality Δ салыстыру | | |
| Ұқсас ұзындықтарды бірге өңдеу hetero сценарийінде padding шығынын азайтады | Бірдей job-тарда padding үлесін, қадам уақытын, SLA job/GPU-сағ және quality Δ өлшеу | | |
| Optimizer қадамдарының арасында fast job қабылдау burst кідірісін азайтады | Қазіргі FIFO саясатымен fast slowdown p95, batch max wait және SLA-дағы job санын салыстыру | | |
| Әр адаптердің token loss, градиенті мен optimizer күйін бөлек ұстау көрші job ықпалын шектейді | Canary және garbage-neighbour раундтарында барлық isolation loss айырмасын өлшеу | | |
