"""Request bodies. Every list and number is bounded."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import Annotated

AnimeId = Annotated[int, Field(strict=True, gt=0, le=10_000_000)]
MAX_RESULTS = 30


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FindSimilarReq(BaseModel):  # original endpoint: unknown fields stay tolerated
    anime_name: str = Field(min_length=1, max_length=200)
    media_type: str = Field(min_length=1, max_length=20)


class Pick(Request):
    anime_id: AnimeId
    weight: float = Field(default=1.0, ge=0, le=1000, allow_inf_nan=False)


class FusionReq(Request):
    picks: list[Pick] = Field(min_length=2, max_length=5)
    limit: int = Field(default=12, ge=1, le=MAX_RESULTS)


class TogetherReq(Request):
    first: list[AnimeId] = Field(min_length=1, max_length=5)
    second: list[AnimeId] = Field(min_length=1, max_length=5)
    strategy: Literal["average", "minimum"] = "average"
    influence: float = Field(default=0.5, ge=0, le=1, allow_inf_nan=False)
    limit: int = Field(default=12, ge=1, le=MAX_RESULTS)


class DiscoverReq(Request):
    liked: list[AnimeId] = Field(default_factory=list, max_length=500)
    disliked: list[AnimeId] = Field(default_factory=list, max_length=500)
    skipped: list[AnimeId] = Field(default_factory=list, max_length=500)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
