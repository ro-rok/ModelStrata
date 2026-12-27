"""
A recipe is the intent: which preparation steps, in which order, against which target.
It holds no data, no learned values and no identifiers. Learned values live in a fitted pipeline.
"""
import hashlib
import json
import re
from typing import Annotated, Any, Literal, Union

from pydantic import (BaseModel, ConfigDict, Field, ValidationError, field_validator, model_serializer,
                      model_validator)

from app.config import MAX_COLUMNS, MAX_STEPS
from app.ml.errors import PipelineError

RECIPE_VERSION = 1
MAX_DOCUMENT_BYTES = 64 * 1024
MODEL_KEYS = (
    "logistic", "random_forest", "decision_tree", "knn", "svm", "xgboost", "lightgbm", "naive_bayes",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Step(_Strict):
    id: str = Field(min_length=1, max_length=40, pattern=r"^[A-Za-z0-9_\-]+$")
    # Runs on the whole table, test rows included. Only ever a description of a leaking pipeline: the audit
    # reports it and the engine refuses to run it. Left out of the JSON when false, so old recipes do not change.
    before_split: bool = False

    @model_serializer(mode="wrap")
    def _omit_default(self, handler):
        data = handler(self)
        if not data.get("before_split"):
            data.pop("before_split", None)
        return data


class _ColumnStep(_Step):
    columns: list[str] = Field(min_length=1, max_length=MAX_COLUMNS)

    @field_validator("columns")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("a column is listed twice")
        return value


class DropColumns(_ColumnStep):
    op: Literal["drop_columns"]


class DropMissingRows(_ColumnStep):
    op: Literal["drop_missing_rows"]


class Impute(_ColumnStep):
    op: Literal["impute"]
    method: Literal["mean", "median", "mode", "constant"]
    value: Union[bool, float, str, None] = None

    @model_validator(mode="after")
    def _value_matches_method(self):
        if self.method == "constant" and (self.value is None or str(self.value).strip() == ""):
            raise ValueError("a value is needed to fill with a constant")
        if self.method != "constant" and self.value is not None:
            raise ValueError("a value is only used when filling with a constant")
        if isinstance(self.value, str) and len(self.value) > 200:
            raise ValueError("the fill value is longer than 200 characters")
        return self


class DirectionalFill(_ColumnStep):
    op: Literal["fill_direction"]
    method: Literal["forward", "backward"]


class Encode(_ColumnStep):
    op: Literal["encode"]
    method: Literal["onehot", "ordinal", "label", "binary"]
    drop_first: bool = False


class Skew(_ColumnStep):
    op: Literal["skew"]
    method: Literal["log", "sqrt", "boxcox", "yeojohnson"]


class Scale(_ColumnStep):
    op: Literal["scale"]
    method: Literal["standard", "minmax", "robust", "maxabs"]


class Resample(_Step):
    op: Literal["resample"]
    method: Literal["smote", "random_oversample", "random_undersample"]


Step = Annotated[
    Union[DropColumns, DropMissingRows, Impute, DirectionalFill, Encode, Skew, Scale, Resample],
    Field(discriminator="op"),
]


def _require_unique_ids(steps) -> None:
    ids = [s.id for s in steps]
    if len(set(ids)) != len(ids):
        raise ValueError("two steps have the same id")


class Split(_Strict):
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    seed: int = Field(42, ge=0, le=2**32 - 1)


class Recipe(_Strict):
    recipe_version: Literal[1] = RECIPE_VERSION
    target: str | None = None
    positive_class: str | None = Field(None, max_length=200)
    split: Split = Field(default_factory=Split)
    steps: list[Step] = Field(default_factory=list, max_length=MAX_STEPS)

    @model_validator(mode="after")
    def _ids_unique(self):
        _require_unique_ids(self.steps)
        return self


class RequiredColumn(_Strict):
    name: str
    kind: Literal["numeric", "boolean", "text"]


class RecipeDocument(_Strict):
    """The file a person downloads. `required_columns` lists names and kinds only."""

    format: Literal["automatedml-recipe"]
    recipe_version: Literal[1]
    target: str | None = None
    positive_class: str | None = Field(None, max_length=200)
    split: Split = Field(default_factory=Split)
    steps: list[Step] = Field(default_factory=list, max_length=MAX_STEPS)
    required_columns: list[RequiredColumn] = Field(default_factory=list, max_length=MAX_COLUMNS)
    models: list[Literal[
        "logistic", "random_forest", "decision_tree", "knn", "svm", "xgboost", "lightgbm", "naive_bayes"
    ]] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def _ids_unique(self):
        _require_unique_ids(self.steps)
        return self

    def recipe(self) -> Recipe:
        return Recipe(target=self.target, positive_class=self.positive_class, split=self.split, steps=self.steps)


def readable(error: ValidationError) -> str:
    """The first few problems pydantic found, without its internal wording."""
    out = []
    for item in error.errors()[:4]:
        where = ".".join(str(p) for p in item["loc"] if not (isinstance(p, str) and re.fullmatch(r"[A-Z]\w+", p)))
        message = item["msg"].removeprefix("Value error, ")
        out.append(f"{where}: {message}" if where else message)
    return "; ".join(out)


def parse_recipe(data: Any) -> Recipe:
    try:
        return Recipe.model_validate(data)
    except ValidationError as exc:
        raise PipelineError(f"The recipe is not valid. {readable(exc)}", "INVALID_RECIPE") from exc


def parse_document(data: Any) -> RecipeDocument:
    if not isinstance(data, dict) or data.get("format") != "automatedml-recipe":
        raise PipelineError("This is not a ModelStrata recipe file.", "INVALID_RECIPE")
    if data.get("recipe_version") != RECIPE_VERSION:
        raise PipelineError(
            f"Recipe version {data.get('recipe_version')!r} is not supported. This app reads version {RECIPE_VERSION}.",
            "UNSUPPORTED_RECIPE_VERSION",
        )
    if len(json.dumps(data)) > MAX_DOCUMENT_BYTES:
        raise PipelineError("The recipe file is too large.", "INVALID_RECIPE")
    try:
        return RecipeDocument.model_validate(data)
    except ValidationError as exc:
        raise PipelineError(f"The recipe is not valid. {readable(exc)}", "INVALID_RECIPE") from exc


def recipe_hash(recipe: Recipe) -> str:
    """Changes whenever anything that affects a fitted model changes."""
    body = json.dumps(recipe.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(body.encode()).hexdigest()[:16]
