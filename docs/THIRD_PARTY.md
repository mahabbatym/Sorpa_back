# Үшінші тарап кітапханалары

Mac-та тексерілген пакет нұсқалары мен лицензиялары орнатылған дистрибутивтердің metadata-сынан алынды. Нұсқа сілтемесі пакетке, оның бастапқы кодына және авторларына апарады. Лицензияның толық мәтіні орнатылған wheel ішіндегі `*.dist-info/licenses/` немесе `*.dist-info/LICENSE*` файлдарында. Python стандартты кітапханасы Python Software Foundation лицензиясымен таратылады.

| Қолданысы | Пакет пен нұсқа | Лицензия |
|---|---|---|
| API | [fastapi 0.122.0](https://pypi.org/project/fastapi/0.122.0/) | MIT |
| API | [pydantic 2.12.5](https://pypi.org/project/pydantic/2.12.5/) | MIT |
| API | [uvicorn 0.38.0](https://pypi.org/project/uvicorn/0.38.0/) | BSD-3-Clause |
| API | [annotated-doc 0.0.7](https://pypi.org/project/annotated-doc/0.0.7/) | MIT |
| API | [annotated-types 0.8.0](https://pypi.org/project/annotated-types/0.8.0/) | MIT |
| API | [anyio 4.11.0](https://pypi.org/project/anyio/4.11.0/) | MIT |
| API | [click 8.3.1](https://pypi.org/project/click/8.3.1/) | BSD-3-Clause |
| API | [h11 0.16.0](https://pypi.org/project/h11/0.16.0/) | MIT |
| API | [idna 3.20](https://pypi.org/project/idna/3.20/) | BSD-3-Clause |
| API | [pydantic-core 2.41.5](https://pypi.org/project/pydantic-core/2.41.5/) | MIT |
| API | [sniffio 1.3.1](https://pypi.org/project/sniffio/1.3.1/) | MIT OR Apache-2.0 |
| API | [starlette 0.50.0](https://pypi.org/project/starlette/0.50.0/) | BSD-3-Clause |
| API | [typing-extensions 4.16.0](https://pypi.org/project/typing-extensions/4.16.0/) | PSF-2.0 |
| API | [typing-inspection 0.4.5](https://pypi.org/project/typing-inspection/0.4.5/) | MIT |
| Тест | [httpx 0.28.1](https://pypi.org/project/httpx/0.28.1/) | BSD-3-Clause |
| Тест | [pytest 9.0.2](https://pypi.org/project/pytest/9.0.2/) | MIT |
| Тест | [certifi 2026.11.20](https://pypi.org/project/certifi/2026.11.20/) | MPL-2.0 |
| Тест | [httpcore 1.0.9](https://pypi.org/project/httpcore/1.0.9/) | BSD-3-Clause |
| Тест | [iniconfig 2.3.1](https://pypi.org/project/iniconfig/2.3.1/) | MIT |
| Тест | [packaging 26.4](https://pypi.org/project/packaging/26.4/) | Apache-2.0 OR BSD-2-Clause |
| Тест | [pluggy 1.7.0](https://pypi.org/project/pluggy/1.7.0/) | MIT |
| Тест | [pygments 2.21.0](https://pypi.org/project/pygments/2.21.0/) | BSD-2-Clause |

## Day 2 training және бағалау

| Қолданысы | Жоба | Лицензия |
|---|---|---|
| Alpaca formatting және assistant mask | [soup-cli 0.78.0](https://pypi.org/project/soup-cli/0.78.0/) | Apache-2.0 |
| Qwen3-0.6B база мен tokenizer | [Qwen, бекітілген revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | Apache-2.0 |
| Модель құру және жүктеу | [Transformers 5.16.1](https://pypi.org/project/transformers/5.16.1/), [Tokenizers 0.23.3](https://pypi.org/project/tokenizers/0.23.3/), [Hugging Face Hub 1.16.1](https://pypi.org/project/huggingface-hub/1.16.1/) | Apache-2.0 |
| Tensor export | [Safetensors 0.8.0](https://pypi.org/project/safetensors/0.8.0/) | Apache-2.0 |
| Autograd, CUDA, AdamW | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-3-Clause, жинақталған компонент лицензиялары пакетте |
| CPU эталоны және таза процесте adapter load | [PEFT 0.20.0](https://pypi.org/project/peft/0.20.0/), [Accelerate 1.16.0](https://pypi.org/project/accelerate/1.16.0/) | Apache-2.0 |
| Стенд деректері | [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |

CPU тестінде torch 2.9.1 пайдаланылды. Kaggle-де CUDA wheel image-ден алынады. Жеке service venv-ке PEFT орнату талап етілмейді. Ресми бағалау ортасына soup-cli train extra орнатылып, README нұсқауына сай torchao өшіріледі.
