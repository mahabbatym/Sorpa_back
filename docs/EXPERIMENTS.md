# Өлшеу журналы

Әр тәжірибеде бірдей workload пен seed қолданып, екі нұсқаның нәтижесін салыстыру қажет. GPU-дағы тексерулер Day 2-ден басталады. Өлшем алынғанда hardware, software нұсқалары мен run каталогы бірге жазылады.

| Hypothesis | How tested | Measured result | Conclusion |
|---|---|---|---|
| Бірнеше адаптерді ортақ forward/backward арқылы өткізу tiny throughput-ын өсіреді | Бір адаптерлік және ортақ қадаммен tiny сценарийдегі SLA job/GPU-сағ, peak VRAM және quality Δ салыстыру | | |
| Ұқсас ұзындықтарды бірге өңдеу hetero сценарийінде padding шығынын азайтады | Бірдей job-тарда padding үлесін, қадам уақытын, SLA job/GPU-сағ және quality Δ өлшеу | | |
| Optimizer қадамдарының арасында fast job қабылдау burst кідірісін азайтады | Қазіргі FIFO саясатымен fast slowdown p95, batch max wait және SLA-дағы job санын салыстыру | | |
| Әр адаптердің token loss, градиенті мен optimizer күйін бөлек ұстау көрші job ықпалын шектейді | Canary және garbage-neighbour раундтарында барлық isolation loss айырмасын өлшеу | | |

## Day 2 V0 · Mac CPU

| Гипотеза | Тексеру тәсілі | Өлшем | Қорытынды |
|---|---|---|---|
| V0 PEFT-тің forward және градиентін қайталайды | Шағын FP32 Qwen3, ортақ A/B, нөлдік және оқытылғанға ұқсас нөлден өзге B | Max abs forward 0, gradient 0 | CPU-да расталды |
| Token-weighted accumulation PEFT + AdamW-мен сәйкес | 9 мысал, batch 8, micro-batch 2, екі epoch, төрт қадам, толық батчпен салыстыру | Max abs салмақ 1.49012e-8, loss 4.76837e-7 | CPU-да расталды |
| Формат пен loss mask арнайы мәтінде де Soup-пен сәйкес | Qwen tokenizer, `<\|im_end\|>`, `<\|im_start\|>assistant`, `<think>`, input және output | Тексерілген төрт жолдың input_ids пен labels айырмасы 0 | User turn masked. Assistant turn-ға кірген header, бос think блогы, жауап, end және соңғы newline эталон бойынша supervised |
| Адаптер таза базаға жүктеледі | Бір job → TAR → жаңа Python процесі; QV, attention, all-linear үшін кезектесіп load/set/delete | Жүктелген модельдің logits-і CPU-да atol 1e-5 шегінде | CPU-да расталды |
| Ашық seed quality және isolation шектен өтеді | Бір T4-тегі sample және екі T4-тегі ресми толық стенд | Kaggle өлшемі күтілуде | Ашық |
| 60-тан асқан job-тан кейін тірі GPU tensor жады өспейді | Әр worker-дің job соңындағы allocated және reserved қатарын бөлек сақтау | Kaggle өлшемі күтілуде | Ашық |

Ресми brief негізгі сценарийлерде 32–320 мысал көрсетеді. README-дегі quick генераторы 8–16 мысал жасайды, сондықтан API ең кіші мәнді 8 деп сақтайды. Эталонның өзі қолданатын Soup нұсқасына байланысты Day 1 click pin-і 8.3.1-ге ауысты. PyTorch пен CUDA image үйлесімі, cold readiness ≤300 с, толық GPU quality, isolation және score нақты стендте өлшенеді.

2026-12-01 күні бастапқы 50 тест және соңғы 74 тест өтті (50 Day 1 + 24 Day 2). Бұған қоса, бөлек localhost серверінде ресми `stand_drive.api_checks` шағын Qwen3 CPU trainer-імен өтті. Нәтижеде авторизация 404, қате job 400, ерте download 409, дайын download 200 және екі TAR мүшесі расталды. Full stand пен GPU score үшін өлшем әлі жоқ.

### DAY 2 аудиті · 2026-12-01

Бастапқы DAY 2 тапсырмасы, 4 күндік PDF жоспар, ресми brief, contest.json және бағалау коды тексерілді. dfd6785 көшірмесінде 50 тест, аудит алдында 74 тест, екі түзетуден кейін offline CPU режимінде 76 тест өтті. Tokenizer жад қатесін worker-ге береді. Жоқ LoRA target жартылай адаптерді тоқтатып, бастапқы модульдерді қалпына келтіреді. pip check өтті. Шағын Qwen3 FP32 мен PEFT салыстыруында forward және gradient max absolute error 0, төрт қадамнан кейін weights 1.49012e-8, loss 4.76837e-7. Бөлек localhost серверінде ресми stand_drive.api_checks өтті. Бастапқы тапсырмадағы 11 harness SHA-256 сәйкес.

**DAY 2 candidate safe version. GPU_PENDING.** Тек #1 ресми екі T4 прогоны quality, isolation, API және барлық адаптердің жеткізілуін растағаннан кейін GPU readiness бағаланады. Score өлшенбеді.
