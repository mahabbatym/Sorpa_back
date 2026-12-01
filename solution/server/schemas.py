from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


def utf8(value: str) -> str:
    value.encode("utf-8")
    return value


def nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("expected nonblank text")
    return value


Text = Annotated[str, AfterValidator(utf8), AfterValidator(nonblank)]
Tier = Literal["fast", "batch"]
Status = Literal["queued", "running", "done", "failed"]
QV = {"q_proj", "v_proj"}
ATTENTION = QV | {"k_proj", "o_proj"}
ALL_LINEAR = ATTENTION | {"up_proj", "down_proj", "gate_proj"}


class Schema(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False, frozen=True)


class Example(Schema):
    instruction: Text
    output: Text
    input: Annotated[str, AfterValidator(utf8)] = ""


class LoRA(Schema):
    r: int = Field(ge=4, le=64)
    alpha: int
    targets: list[str]

    @model_validator(mode="after")
    def check_lora(self) -> Self:
        modules = set(self.targets)
        if len(modules) != len(self.targets) or modules not in (QV, ATTENTION, ALL_LINEAR):
            raise ValueError("unsupported target module set")
        if self.alpha != 2 * self.r:
            raise ValueError("expected alpha = 2 * r")
        return self


class Train(Schema):
    lr: float = Field(ge=1e-4, le=2e-4)
    epochs: int = Field(ge=1, le=2)
    batch_size: int = Field(ge=1, le=16)
    max_len: int = Field(ge=128, le=1024)
    seed: int


class JobRequest(Schema):
    job_id: Text
    tier: Tier
    lora: LoRA
    train: Train
    examples: list[Example] = Field(min_length=8, max_length=320)

    @property
    def total_steps(self) -> int:
        batch = self.train.batch_size
        return ((len(self.examples) + batch - 1) // batch) * self.train.epochs


class Receipt(Schema):
    job_id: str
    token: str
    tier: Tier
    deadline: float


class JobStatus(Schema):
    status: Status
    done_steps: int
    total_steps: int
    loss: float | None = None
    done_at: float | None = None
