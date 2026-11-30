# Sorpa Back — Soup Multi-LoRA

Frozen Qwen/Qwen3-0.6B базасында бірнеше қолданушының LoRA адаптерін ортақ батчта оқытуға арналған сервис. **Day 1** HTTP API, job тіркелімі, fast/batch кезегі және TAR экспортын қамтиды. Кәдімгі іске қосуда GPU worker әлі қосылмағандықтан, қабылданған job `failed` күйіне өтеді. Тесттер жеке енгізілетін mock worker арқылы толық `queued → running → done → download` жолын тексереді.

## Mac-та іске қосу

Репозиторий түбірінде Python 3.11+ қолданыңыз. Осы кезең macOS arm64 пен Python 3.13.7-де тексерілді.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r solution/requirements-dev.txt
python -m pip check
python -m pytest -q
bash solution/run.sh
```

Екінші терминалдан readiness пен санауыштарды алуға болады.

```bash
curl -fsS http://127.0.0.1:8000/v1/stats
```

Сервис бос кезде жауап `{"submitted":0,"queued":0,"running":0,"done":0,"failed":0}`. Тоқтату үшін бірінші терминалда Ctrl+C басыңыз. `run.sh` белсенді virtualenv-ті пайдаланады, ол жоқ болса `solution/.venv` құрады. Жаңа ортада тек runtime requirements орнатылады. Тәуелділіктер орнатылғанда `PIP_NO_INDEX=1 bash solution/run.sh` арқылы пакеттер индексіне жүгінбей бастауға болады.

## Файлдар

| Орналасуы | Мақсаты |
|---|---|
| [solution/server](solution/server/) | API, request/response схемалары, токен тексерісі, thread-safe job registry |
| [solution/engine](solution/engine/) | Scheduler мен worker интерфейстері, екі файлдан TAR жариялау |
| [solution/tests](solution/tests/) | CPU тесттері және тесттік worker |
| [Талаптар](docs/REQUIREMENTS.md) | API, ресми оқу параметрлері, SLA, quality, isolation және score |
| [Архитектура](docs/ARCHITECTURE.md) | Қатарлас сұраулар, job өмірлік циклі және Day 2 интеграциясы |
| [Өлшеу журналы](docs/EXPERIMENTS.md) | GPU тәжірибелерінің гипотезалары мен өлшеу тәсілдері |
| [Лицензиялар](docs/THIRD_PARTY.md) | Бекітілген тікелей және транзитивті пакеттер, сілтемелер мен лицензиялар |

## Kaggle ортасы

Day 1 API мен тесттері үшін модель, PyTorch, CUDA, PEFT немесе torchao қажет емес. Runtime және тест пакеттері бөлек бекітілген. FastAPI 0.122.0, Pydantic 2.12.5 және Uvicorn 0.38.0 осы Mac-та бір ортада тексерілді. HTTPX 0.28.1 мен pytest 9.0.2 тек dev ортаға орнатылады.

Ресми harness `soup-cli[train]==0.78.0` қолданады. Kit README-і Kaggle image-дегі torchao 0.10 PEFT LoRA құруына кедергі болатынын көрсетеді. Day 2-де нақты Kaggle сессиясында Python, драйвер, CUDA, PyTorch және PEFT нұсқаларын жазып, екі T4-тың көрінуін, fp16 forward/backward пен PEFT save/load-ты тексеру қажет. Осы өлшемнен кейін GPU тәуелділіктері жеке бекітіледі. Score шегі — 1.2, мақсат — 1.6. Day 1-де GPU нәтижесі өлшенген жоқ.
