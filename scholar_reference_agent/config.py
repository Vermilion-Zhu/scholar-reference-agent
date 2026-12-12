"""Read and validate a survey configuration before starting a run."""

import json
import os
from datetime import date
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
OPENAI_SETTINGS = ("OPENAI_BASE_URL", "OPENAI_API_KEY", "OPENAI_MODEL")


def load_openai_settings() -> dict[str, str]:
    """Read simple KEY=VALUE entries for unset model settings from the root .env."""
    settings = {name: os.environ[name] for name in OPENAI_SETTINGS if name in os.environ}
    if len(settings) == len(OPENAI_SETTINGS):
        return settings
    try:
        lines = (REPO_ROOT / ".env").read_text(encoding="utf-8-sig").splitlines()
    except FileNotFoundError:
        return settings
    for line in lines:
        name, equals, value = line.partition("=")
        name = name.strip()
        if not equals or name not in OPENAI_SETTINGS or name in settings:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        settings[name] = value
    return settings


def require_object(value: object, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} 必须是 JSON 对象")
    return value


def has_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def read_date(value: object, field: str) -> date:
    if isinstance(value, str):
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            pass
        else:
            if parsed.isoformat() == value:
                return parsed
    raise ValueError(f"{field} 必须是 YYYY-MM-DD 格式的有效日期")


def load_config(path: Path) -> dict:
    config = require_object(json.loads(path.read_text(encoding="utf-8-sig")), "配置")
    scholar = require_object(config.get("scholar"), "scholar")
    scope = require_object(config.get("scope"), "scope")

    if not has_text(scholar.get("name")):
        raise ValueError("scholar.name 必须是非空字符串")
    identity_fields = ("homepage", "orcid", "affiliation", "profile_url")
    if not any(has_text(scholar.get(field)) for field in identity_fields):
        raise ValueError("scholar 至少需要一个消歧线索（主页、ORCID、机构或学术主页）")

    seed_works = config.get("seed_works", [])
    if not isinstance(seed_works, list) or not all(map(has_text, seed_works)):
        raise ValueError("seed_works 必须是由非空论文标识组成的列表")

    start = read_date(scope.get("start_date"), "scope.start_date")
    end = read_date(scope.get("end_date"), "scope.end_date")
    if start > end:
        raise ValueError("scope.start_date 必须早于或等于 scope.end_date")

    sources = scope.get("sources")
    if not isinstance(sources, list) or not sources or not all(map(has_text, sources)):
        raise ValueError("scope.sources 必须是由非空字符串组成的非空列表")
    for field in ("work_selection", "citation_selection"):
        if not has_text(scope.get(field)):
            raise ValueError(f"scope.{field} 必须是非空字符串")

    budget_fields = (
        "max_representative_works",
        "max_candidates_per_work",
        "max_full_text_checks_per_work",
        "max_requests",
        "max_model_calls",
    )
    for field in budget_fields:
        value = scope.get(field)
        if type(value) is not int or value < 1:
            raise ValueError(f"scope.{field} 必须是正整数")
    if scope["max_full_text_checks_per_work"] > scope["max_candidates_per_work"]:
        raise ValueError("scope.max_full_text_checks_per_work 不能超过每篇代表作的候选数量")
    return config
