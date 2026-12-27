"""Which titles may be shown. Anything not positively classified as safe is left out."""
from __future__ import annotations

ALLOWED_RATINGS = frozenset({"g", "pg", "pg_13", "r"})  # excludes r+ (nudity) and rx
BLOCKED_GENRES = frozenset({"hentai", "erotica"})


def rejection_reason(node: dict) -> str | None:
    """None when the MyAnimeList entry may be shown, otherwise why not."""
    genres = {str(g.get("name", "")).lower() for g in node.get("genres") or [] if isinstance(g, dict)}
    if genres & BLOCKED_GENRES:
        return "adult"
    nsfw, rating = node.get("nsfw"), node.get("rating")
    if nsfw is not None and nsfw != "white":
        return "adult"
    if rating is not None and rating not in ALLOWED_RATINGS:
        return "adult"
    if nsfw is None or rating is None:
        return "unclassified"
    return None


def has_enough_metadata(node: dict) -> bool:
    picture = node.get("main_picture") or {}
    return bool(node.get("title") and node.get("media_type") and (picture.get("medium") or picture.get("large")))
