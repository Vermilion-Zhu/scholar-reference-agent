"""Verify citing-paper signatures against identity evidence supplied independently of the LLM.

Pass a trusted local-only lookup as assess_run(..., author_verifier=lookup). It receives each
v1 Author in the citing paper. Return None to skip it, an empty sequence to record
an unsuccessful check, or IdentityRecords transcribed from official sources.
Each record's sources must attest to its name, identifiers and stated distinction.
For an HTTPS authority, pass RemoteAuthorVerifier(url_for, decode). Its transport
charges the shared budget before each GET. Its callbacks only select the URL and
decode the authority's response, without doing their own I/O.
"""

import json
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from ipaddress import ip_address
from typing import Protocol
from urllib import error, request
from urllib.parse import urlsplit

from ..config import has_text
from .transport import https_opener, require_https


@dataclass(frozen=True)
class IdentityRecord:
    name: str
    ids: dict[str, str]
    distinction: str | None
    sources: Sequence[dict]


class RequestBudget(Protocol):
    requests: int


class _RequestsExhausted(ValueError):
    pass


class RemoteAuthorVerifier:
    """One HTTPS JSON request per selected signature. The decoder returns sourced identity records."""

    def __init__(self, url_for: Callable[[dict], str | None],
                 decode: Callable[[object], Sequence[IdentityRecord]], timeout: float = 30):
        self.url_for = url_for
        self.decode = decode
        self.timeout = timeout
        self._opener = https_opener()

    def lookup(self, author: dict, budget: RequestBudget) -> Sequence[IdentityRecord] | None:
        url = self.url_for(author)
        if url is None:
            return None
        require_https(url)
        req = request.Request(url, headers={"Accept": "application/json"})
        if budget.requests <= 0:
            raise _RequestsExhausted("外部请求预算已耗尽，未发送作者核验请求。")
        budget.requests -= 1
        try:
            with self._opener.open(req, timeout=self.timeout) as response:
                payload = json.load(response)
        except error.HTTPError as exc:
            exc.close()
            raise
        return self.decode(payload)


AuthorVerifier = Callable[[dict], Sequence[IdentityRecord] | None] | RemoteAuthorVerifier
AuthorEvent = Callable[[str, str, str, int], None]


def candidate_signatures(paper: dict) -> list[dict]:
    """Validate A's citing-paper signatures before paying for assessment."""
    if not isinstance(paper, dict) or not isinstance(paper.get("authors"), list):
        raise ValueError("Expected citing_paper.authors array for identity verification")
    signatures = []
    for author in paper["authors"]:
        if not isinstance(author, dict) or not has_text(author.get("name")):
            raise ValueError("Expected candidate author with a name")
        ids = author.get("ids")
        affiliations = author.get("affiliations")
        if not isinstance(ids, dict) or not all(has_text(k) and has_text(v) for k, v in ids.items()):
            raise ValueError("Expected candidate author IDs as nonempty strings")
        if not isinstance(affiliations, list) or not all(map(has_text, affiliations)):
            raise ValueError("Expected candidate author affiliations array of names")
        signatures.append({"name": author["name"], "ids": dict(ids), "affiliations": list(affiliations)})
    return signatures


def public_reference(source: dict) -> dict | None:
    fields = ("provider", "url", "retrieved_at")
    if not isinstance(source, dict) or not all(has_text(source.get(k)) for k in fields):
        return None
    try:
        url = urlsplit(source["url"])
        host = (url.hostname or "").rstrip(".").lower()
        when = datetime.fromisoformat(source["retrieved_at"])
        if (when.tzinfo is None or url.scheme not in {"http", "https"} or url.username is not None
                or url.port == 0 or url.netloc.endswith(":") or any(c.isspace() for c in url.netloc)
                or not host or host == "localhost" or host.endswith((".localhost", ".local"))):
            return None
    except ValueError:
        return None
    try:
        public_host = ip_address(host).is_global
    except ValueError:
        try:
            labels = host.encode("idna").decode("ascii").split(".")
        except UnicodeError:
            return None
        public_host = (len(labels) > 1 and not labels[-1].isdigit()
                       and all(re.fullmatch(r"(?!-)[a-zA-Z0-9-]{1,63}(?<!-)", label)
                               for label in labels))
    return {key: source[key] for key in fields} if public_host else None


def _check(author: dict, records: Sequence[IdentityRecord]) -> dict:
    name, ids = author["name"], author["ids"]
    signature = " ".join(name.split()).casefold()
    result = {"author_name": name, "author_ids": dict(ids), "status": "unverified",
              "distinction": None, "sources": [], "reason": "没有可回查的匹配身份资料。"}
    ambiguous = False
    verified = []
    # Follow shared identifiers amongst same-name profiles before selecting a source.
    # Conflicting profiles may share the ORCID even when one disagrees with A's OpenAlex ID.
    pending = [rec for rec in records if " ".join(rec.name.split()).casefold() == signature]
    linked = dict(ids)
    while pending:
        remaining = []
        for rec in pending:
            common = linked.keys() & rec.ids.keys()
            if not any(has_text(linked[k]) and linked[k] == rec.ids[k] for k in common):
                remaining.append(rec)
                continue
            if any(linked[k] != rec.ids[k] for k in common):
                result.update(status="ambiguous", reason="同署名资料共享作者标识，但另一项作者 ID 冲突。")
                return result
            linked.update(rec.ids)
        if len(remaining) == len(pending):
            break
        pending = remaining
    for rec in records:
        same_name = " ".join(rec.name.split()).casefold() == signature
        common = ids.keys() & rec.ids.keys()
        matching = {k for k in common if has_text(ids[k]) and ids[k] == rec.ids[k]}
        if not same_name or not common or matching != common:
            ambiguous |= same_name or bool(matching)
            continue
        sources = [ref for s in rec.sources if (ref := public_reference(s)) is not None]
        if not sources:
            continue
        verified.append((rec, sources))
    if verified:
        # Prefer a documented distinction. The output cites the specific record used.
        rec, sources = next(((r, refs) for r, refs in verified if has_text(r.distinction)),
                            verified[0])
        distinction = rec.distinction.strip() if has_text(rec.distinction) else None
        result.update(status="verified", distinction=distinction, sources=sources,
                      reason="候选论文署名及共同作者 ID 与独立公开来源一致。")
    elif ambiguous:
        result.update(status="ambiguous", reason="署名或作者 ID 仅有部分匹配，无法唯一确认身份。")
    return result


def author_checks(authors: Sequence[dict], verifier: AuthorVerifier | None, *,
                  budget: RequestBudget | None = None, on_event: AuthorEvent | None = None) -> list[dict]:
    checks = []
    if verifier is not None:
        if authors and isinstance(verifier, RemoteAuthorVerifier) and budget is None:
            raise ValueError("Remote identity verification requires a shared request budget")
        for author in authors:
            before = budget.requests if budget is not None else 0
            outcome = "ok"
            try:
                if isinstance(verifier, RemoteAuthorVerifier):
                    records = verifier.lookup(deepcopy(author), budget)
                else:
                    records = verifier(deepcopy(author))
                check = _check(author, records) if records is not None else None
                if check is None:
                    outcome = "skipped"
            except _RequestsExhausted as exc:
                outcome = "skipped"
                check = _check(author, ())
                check["reason"] = str(exc)
            except Exception as exc:
                # A failing injected provider must not discard the citation or other authors.
                outcome = "failed"
                check = _check(author, ())
                cause = f"HTTP {exc.code}" if isinstance(exc, error.HTTPError) else type(exc).__name__
                check["reason"] = f"身份核验来源读取失败（{cause}）。"
            if check is not None:
                checks.append(check)
            if on_event is not None:
                detail = f"{check['status']}：{check['reason']}" if check else "未选择该作者。"
                used = before - budget.requests if budget is not None else 0
                on_event(author["name"], outcome, detail, used)
    return checks
