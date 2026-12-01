# Sorpa Back · Day 2 V0

Сервис әр job үшін frozen Qwen/Qwen3-0.6B базасында жаңа LoRA адаптерін оқытады. Әр T4 өз моделін жадында ұстайды және ортақ fast/batch кезегінен бір job алады. Клиент дайын PEFT адаптерін авторизацияланған HTTP endpoint арқылы TAR түрінде жүктейді.

## Kaggle

[Kaggle notebook](notebooks/day2_v0.ipynb) ішінде commit SHA енгізіп, T4 ×2, Internet On және ресми harness Dataset таңдаңыз. Notebook бір T4-тегі validation smoke, quick және екі T4-тегі толық ресми стендті іске қосады. GPU өлшемдері Kaggle-де алынады. Нәтижелер `/kaggle/working/stand-out` ішінде сақталады.

## Жергілікті CPU тесттері

Python 3.11–3.13 қажет. Алғашқы іске қосу Qwen репозиторийінен tokenizer мен конфигурацияны жүктейді. Тесттер шағын кездейсоқ базаны пайдаланады.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r solution/requirements-dev.txt
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
```

Кэш толтырылған соң `HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q` қолданыңыз. Жеке кэш үшін `SORPA_TEST_TOKENIZER` мәніне бекітілген revision-ның tokenizer.json, tokenizer_config.json және config.json орналасқан каталогын беруге болады.

## Құжаттар

- [Архитектура және ақаудан қалпына келу](docs/ARCHITECTURE.md)
- [CPU parity және GPU өлшемдерінің журналы](docs/EXPERIMENTS.md)
- [Ресми талаптар](docs/REQUIREMENTS.md)
- [Үшінші тарап кодтары мен лицензиялар](docs/THIRD_PARTY.md)
