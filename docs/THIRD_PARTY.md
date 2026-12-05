# Third-party credits

The links below identify the upstream packages and licences used by the service, tests and evaluator. Python’s standard library uses the Python Software Foundation licence. The official competition kit is distributed with its supplied brief and notices.

| Use | Project | Licence |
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
| Tests | [httpx 0.28.1](https://pypi.org/project/httpx/0.28.1/) | BSD-3-Clause |
| Tests | [pytest 9.0.2](https://pypi.org/project/pytest/9.0.2/) | MIT |
| Tests | [certifi 2026.11.20](https://pypi.org/project/certifi/2026.11.20/) | MPL-2.0 |
| Tests | [httpcore 1.0.9](https://pypi.org/project/httpcore/1.0.9/) | BSD-3-Clause |
| Tests | [iniconfig 2.3.1](https://pypi.org/project/iniconfig/2.3.1/) | MIT |
| Tests | [packaging 26.4](https://pypi.org/project/packaging/26.4/) | Apache-2.0 OR BSD-2-Clause |
| Tests | [pluggy 1.7.0](https://pypi.org/project/pluggy/1.7.0/) | MIT |
| Tests | [pygments 2.21.0](https://pypi.org/project/pygments/2.21.0/) | BSD-2-Clause |

## Training and evaluation

| Use | Project | Licence |
|---|---|---|
| Base model and tokenizer | [Qwen3-0.6B, evaluated revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) | Apache-2.0 |
| Alpaca formatting and assistant labels | [Soup CLI 0.78.0](https://pypi.org/project/soup-cli/0.78.0/) | Apache-2.0 |
| Autograd, CUDA, AdamW | [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style, includes third-party notices |
| Model and tokenizer loading | [Transformers](https://github.com/huggingface/transformers), [Tokenizers](https://github.com/huggingface/tokenizers), [Hub](https://github.com/huggingface/huggingface_hub) | Apache-2.0 |
| Tensor serialization | [safetensors](https://github.com/huggingface/safetensors) | Apache-2.0 |
| Reference training and evaluation | [PEFT](https://github.com/huggingface/peft), [Accelerate](https://github.com/huggingface/accelerate), [TRL](https://github.com/huggingface/trl) | Apache-2.0 |
| Benchmark examples | [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | CC BY-SA 3.0 |

Runtime and development pins are kept with the evaluated solution. Kaggle’s CUDA build is supplied by the machine image. [Runtime pins](../solution/requirements-engine.txt) · [Development pins](../solution/requirements-dev.txt)
