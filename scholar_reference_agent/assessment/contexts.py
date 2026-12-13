"""B's v1 records are the authority for the text and its physical location."""

import csv
import json
import re
from collections.abc import Collection, Iterable
from pathlib import Path
from typing import NamedTuple, Protocol
from urllib.parse import urlsplit

from ..config import has_text, require_object

Pair = tuple[str, str]
STATUSES = {"located", "full_text_unavailable", "parse_failed", "citation_not_located",
            "not_checked_budget"}
VERSION_KINDS = {"published", "preprint", "accepted_manuscript", "unknown"}
VERSION_FORMATS = {"html", "pdf", "unknown"}


def pair(item: dict) -> Pair:
    return item["target_work_id"], item["citing_work_id"]


def envelope(run_id: str, items: list) -> dict:
    return {"schema_version": "1.0", "run_id": run_id, "items": items}


def validate_document(doc: dict) -> dict:
    require_object(doc, "run document")
    if (doc.get("schema_version") != "1.0" or not has_text(doc.get("run_id"))
            or not isinstance(doc.get("items"), list)):
        raise ValueError("Expected a v1.0 run document with run_id and items")
    return envelope(doc["run_id"], doc["items"])


def read_document(path: Path) -> dict:
    return validate_document(json.loads(path.read_text(encoding="utf-8-sig")))


class ContextSource(Protocol):
    run_id: str

    def records(self) -> Iterable[dict]: ...
    def sections(self, key: Pair) -> tuple[str, ...]: ...
    def expand(self, key: Pair, section: str) -> list[dict]: ...


def normalize_locator(raw: dict) -> dict:
    require_object(raw, "locator")
    loc = {field: raw.get(field) for field in ("page", "section", "paragraph")}
    for field in ("page", "paragraph"):
        if loc[field] is not None and (type(loc[field]) is not int or loc[field] < 1):
            raise ValueError(f"Invalid locator {field}")
    if loc["section"] is not None and not has_text(loc["section"]):
        raise ValueError("Invalid locator section")
    if all(value is None for value in loc.values()):
        raise ValueError("Missing fragment locator")
    return loc


def text_fields(raw: dict, fields: tuple[str, ...]) -> dict:
    result = {}
    for field in fields:
        if not has_text(raw.get(field)):
            raise ValueError(f"Missing or invalid text field: {field}")
        result[field] = raw[field]
    return result


PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n|\u2029")
FUNCTION_WORDS = frozenset("a an the and or for as by at in of on with to from this that these those "
                           "its it we they is was are were i our their not".split())


class QuoteSpan(NamedTuple):
    start: int
    end: int
    exact_text: str


class EvidenceRejected(ValueError):
    """A structurally valid proposal failed to establish evidence."""


def _quote_spans(quote, context):
    def token_pattern(token):
        # Only insert optional breaks between letters. A quoted hyphen stays mandatory.
        parts = []
        for i, char in enumerate(token):
            if i and token[i - 1].isalpha() and char.isalpha():
                parts.append(r"(?:[-‐][^\S\n]*(?:\n[^\S\n]*)?)?")
            parts.append(re.escape(char))
        return "".join(parts)

    pattern = r"\s+".join(map(token_pattern, quote.split()))
    if quote[0].isalnum():
        pattern = r"(?<!\w)" + pattern
    if quote[-1].isalnum():
        pattern += r"(?!\w)"
    # The lookahead counts overlapping occurrences, e.g. "data data" in "data data data".
    return (QuoteSpan(match.start(1), match.end(1), match[1])
            for match in re.finditer("(?=(" + pattern + "))", context)
            if not PARAGRAPH_BREAK.search(match[1]))


def original_quote(quote: str, context: str) -> QuoteSpan:
    """Resolve a substantive short quote to one original span inside a single paragraph."""
    if not has_text(quote):
        raise ValueError("Missing or invalid quote")
    if PARAGRAPH_BREAK.search(quote):
        raise EvidenceRejected("Quote crosses a paragraph")
    words = re.findall(r"[^\W_]+", quote)
    if not any(any(ch.isalpha() for ch in w) and w.casefold() not in FUNCTION_WORDS for w in words):
        raise EvidenceRejected("Quote has no substantive token")
    quote = quote.strip()
    spans = _quote_spans(quote, context)
    first = next(spans, None)
    if first is None:
        raise EvidenceRejected("Claim quote not found inside one read paragraph")
    if next(spans, None) is not None:
        raise EvidenceRejected("Ambiguous quote; select a longer unique original quote")
    return first


def normalize_fragment(raw: dict, versions: Collection[str]) -> dict:
    require_object(raw, "fragment")
    frag = text_fields(raw, ("fragment_id", "version_id", "quote", "context", "citation_marker",
                             "matched_reference"))
    if frag["version_id"] not in versions:
        raise ValueError("Unknown fragment version")
    frag["quote"] = original_quote(frag["quote"], frag["context"]).exact_text
    frag["citation_marker"] = " ".join(frag["citation_marker"].split())
    frag["locator"] = normalize_locator(raw.get("locator"))
    return frag


def validate_fragment(frag: dict, versions: Collection[str]) -> None:
    normalize_fragment(frag, versions)


def normalize_record(raw: dict) -> dict:
    require_object(raw, "context record")
    item = text_fields(raw, ("target_work_id", "citing_work_id", "status"))
    if item["status"] not in STATUSES:
        raise ValueError("Invalid context status")
    if not isinstance(raw.get("detail"), str):
        raise ValueError("Expected context detail string")
    for field in ("versions", "fragments"):
        if not isinstance(raw.get(field), list):
            raise ValueError(f"Expected context {field} array")
    versions = {}
    for version in raw["versions"]:
        require_object(version, "version")
        v = text_fields(version, ("version_id", "kind", "url", "format"))
        if v["kind"] not in VERSION_KINDS or v["format"] not in VERSION_FORMATS:
            raise ValueError("Invalid version kind or format")
        url = urlsplit(v["url"])
        if url.scheme not in ("https", "http") or not url.hostname:
            raise ValueError("Expected a public full-text URL")
        if v["version_id"] in versions:
            raise ValueError(f"Duplicate version_id: {v['version_id']}")
        versions[v["version_id"]] = v
    fragments = [normalize_fragment(f, versions) for f in raw["fragments"]]
    if len({f["fragment_id"] for f in fragments}) != len(fragments):
        raise ValueError("Duplicate fragment ID in context record")
    if (item["status"] == "located") != bool(fragments):
        raise ValueError("Inconsistent context status and fragments")
    return dict(item, versions=list(versions.values()), fragments=fragments, detail=raw["detail"])


class JsonContexts:
    """Read B's contexts.json directly. An optional same-version pool simulates B's expansion."""

    def __init__(self, initial: dict, pool: dict | None = None, *, source_passages=None):
        initial = validate_document(initial)
        self.run_id = initial["run_id"]
        self._records = []
        self._pool: dict[Pair, dict[str, list]] = {}
        seen_ids = set()
        versions_by_pair = {}
        if pool is not None:
            pool = validate_document(pool)
            if pool["run_id"] != self.run_id:
                raise ValueError("Expansion pool belongs to a different run")
        for is_pool, doc in ((False, initial), (True, pool)):
            if doc is None:
                continue
            seen_pairs = set()
            for raw in doc["items"]:
                item = normalize_record(raw)
                key = pair(item)
                if key in seen_pairs:
                    raise ValueError(f"Duplicate paper pair: {key}")
                seen_pairs.add(key)
                versions = {v["version_id"]: v for v in item["versions"]}
                if is_pool:
                    if key not in versions_by_pair or any(
                        versions_by_pair[key].get(vid) != v for vid, v in versions.items()
                    ):
                        raise ValueError("Expansion must belong to a known paper pair and version")
                else:
                    versions_by_pair[key] = versions
                    self._records.append(item)
                for frag in item["fragments"]:
                    if source_passages is not None:
                        loc = frag["locator"]
                        v = versions[frag["version_id"]]
                        if v["format"] == "html" or (v["format"] == "unknown" and loc["page"] is None):
                            address = (v["url"], loc["section"], loc["paragraph"])
                        else:
                            address = (v["url"], loc["page"], loc["section"])
                        if not any(frag["context"] in text for text in source_passages.get(address, ())):
                            raise ValueError(f"Context has no original passage at locator {address}")
                    fid = frag["fragment_id"]
                    if fid in seen_ids:
                        raise ValueError(f"Duplicate fragment ID: {fid}")
                    seen_ids.add(fid)
                    if is_pool:
                        section = frag["locator"]["section"]
                        if section is None:
                            raise ValueError("A named section is required for targeted expansion")
                        self._pool.setdefault(key, {}).setdefault(section, []).append(frag)

    @classmethod
    def load(cls, contexts: Path, expansions: Path | None = None, *, passages: Path | None = None):
        index = None
        if passages is not None:
            index = {}
            with passages.open(encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                if not {"url", "section", "text"} <= set(reader.fieldnames or ()):
                    raise ValueError("Passages TSV needs url, section and text columns")
                for row in reader:
                    if not has_text(row["url"]) or not has_text(row["text"]):
                        raise ValueError("Missing source passage text or URL")
                    section = row["section"] or None
                    if not row.get("page") and not row.get("paragraph"):
                        raise ValueError("Expected source passage page or paragraph")
                    if row.get("page"):
                        page = int(row["page"])
                        if page < 1:
                            raise ValueError("Invalid source passage page")
                        index.setdefault((row["url"], page, section), []).append(row["text"])
                    if row.get("paragraph"):
                        paragraph = int(row["paragraph"])
                        if paragraph < 1:
                            raise ValueError("Invalid source passage paragraph")
                        index.setdefault((row["url"], section, paragraph), []).append(row["text"])
        return cls(read_document(contexts), read_document(expansions) if expansions else None,
                   source_passages=index)

    def records(self) -> Iterable[dict]:
        return iter(self._records)

    def sections(self, key: Pair) -> tuple[str, ...]:
        return tuple(self._pool.get(key, {}))

    def expand(self, key: Pair, section: str) -> list[dict]:
        return self._pool[key][section]
