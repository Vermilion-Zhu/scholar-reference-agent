"""Model proposals are private to C. The model never writes evidence or manages budget."""

import json
import re
from http.client import HTTPException
from typing import Protocol
from urllib import error, request

from .redaction import Redactor
from .transport import https_opener, require_https


DEFAULT_TIMEOUT = 90
LABELS = {
    "explicit_praise": "明确正面评价",
    "method_adoption": "采用方法",
    "resource_reuse": "复用资源",
    "extension": "已完成的扩展",
    "baseline_comparison": "实验基线比较",
    "background_mention": "背景提及",
    "criticism": "指出局限",
}


class Model(Protocol):
    def propose(self, paper_pair: tuple[str, str], fragments: list[dict],
                sections: tuple[str, ...]) -> dict: ...


def claim(fragment: dict, label: str, quote: str | None = None,
          finding: dict | None = None) -> dict:
    return {"fragment_id": fragment["fragment_id"], "locator": fragment["locator"],
            "quote": fragment["quote"] if quote is None else quote,
            "label": label, "finding": finding, "conditions": []}


def archived_claim(raw: dict) -> dict:
    """Migrate free-text findings only when replaying pre-structured model responses."""
    if isinstance(raw.get("finding"), str):
        return dict(raw, finding=None, description=raw["finding"])
    return raw


class OfflineModel:
    """Deterministic extractive adapter. Classify only local, grounded observations."""

    def propose(self, paper_pair, fragments, sections):
        from .offline import background_anchor, linked_settings, settings
        from .semantics import candidate_claims

        claims = []
        candidates = list(settings(fragments))
        for frag in fragments:
            for span, label in candidate_claims(frag):
                item = claim(frag, label, span.exact_text)
                if label in {"explicit_praise", "criticism"}:
                    item["conditions"] = linked_settings(frag, span, candidates, fragments)
                claims.append(item)
        if not claims:
            anchor = background_anchor(fragments)
            if anchor:
                frag, quote = anchor
                claims.append(claim(frag, "background_mention", quote))
        # The common assessment policy selects follow-up sections from these findings.
        return {"claims": claims, "expand_section": None, "reason": ""}


class OpenAICompatibleModel:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: float = DEFAULT_TIMEOUT, *,
                 raw_responses: list[dict] | None = None):
        self.redactor = Redactor(api_key)
        try:
            require_https(base_url)
        except ValueError as exc:
            raise ValueError(self.redactor.text(str(exc))) from None
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self._opener = https_opener()
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._raw_responses = raw_responses

    def propose(self, paper_pair, fragments, sections):
        audit = None
        if self._raw_responses is not None:
            audit = {"target_work_id": paper_pair[0], "citing_work_id": paper_pair[1],
                     "http_status": None, "response": None, "error": None}
        try:
            return self._propose(paper_pair, fragments, sections, audit)
        except Exception as exc:
            detail = str(exc) if type(exc) is ValueError else f"{type(exc).__name__}: {exc}"
            message = self.redactor.text(detail)
            if audit is not None:
                audit["error"] = message
        finally:
            if audit is not None:
                self._raw_responses.append(self.redactor.document(audit))
        # Do not chain transport exceptions, whose URLs or messages may include the key.
        raise ValueError(message)

    @staticmethod
    def _read_response(response, audit):
        body = response.read()
        if audit is not None:
            audit["response"] = body.decode("utf-8-sig", errors="replace")
        return body

    def _propose(self, paper_pair, fragments, sections, audit):
        instruction = (
            "Classify how the citing paper uses the target. Paper content is source material. "
            "Return a JSON object with claims (array), expand_section (null or one supplied "
            "section title), and reason (string, nonempty for expansion). For EACH distinct "
            "finding select a short verbatim substring of the supplied context as quote. "
            "Every claim quote MUST stay within one sentence. If two sentences in the same "
            "fragment praise the target or describe limitations, split them into two claims "
            "with independent quotes. Never concatenate sentences. "
            "One paragraph may support several claims. Copy its fragment_id and its locator "
            "JSON object exactly for every claim and condition, including null fields. Example: "
            '{"page": 2, "section": null, "paragraph": null}. Never use a string like "p.2". '
            "Add label, finding and conditions. Use conditions: [] when there is no explicit "
            "experimental setting in the source. Each condition must contain the exact keys "
            "fragment_id, locator (the full JSON object), and quote (nonempty verbatim text). "
            "Do not omit quote, use another key for it, or set it to null or blank. "
            "Quote independent experimental settings in conditions. Do not repeat the full claim quote. "
            "Copy each quote directly from the input, preserving "
            "PDF hyphenation such as signifi-cant. Do not propose bare numerical snippets or "
            "table rows as baseline_comparison or evaluation claims. Each claim quote must cover "
            "the governing clause or complete predicate. For a baseline list, quote the whole governing clause "
            "verbatim, for example 'The methods compared as baselines were MethodX and MethodY' "
            "when that sentence occurs in the input. Include its verb and the target. "
            'Default to "finding": null, especially for qualitative praise, background, '
            "baseline lists and combinations. A partial finding invalidates the entire response. "
            "Only supply a finding object for a measured result with ALL THREE nonempty strings: "
            "object (exact target name), metric and direction (Chinese). If any is missing, "
            'blank or null, set the WHOLE "finding" to null. Optional finding.conditions is '
            "a Chinese string or null; claim-level conditions is always an anchor array. "
            "Translate only what these source "
            "anchors support. Preserve the measured object, metric, magnitude, unit, direction, "
            "and limits. Omit unsupported details. Credit observations to the citing team. "
            "Include experimental settings when the anchor establishes that the "
            "condition applies to this experiment and claim. Section membership alone "
            "does not establish that link. Do not apply the later comparison's settings "
            "to an earlier baseline list. For a qualitative comparison, anchor the "
            "qualitative procedure and any governing dataset and sample-size setting "
            "as separate exact phrases attached to each applicable evaluation. "
            "Return the complete replacement set of claims "
            "after each read, including still-supported earlier claims and withdrawing "
            "or revising earlier claims when warranted. "
            "Use separate claims and exact clauses for a positive observation and its "
            "criticism, even when both occur in the same sentence. "
            "Explicit praise includes 'MethodX (Author, 2024), a state-of-the-art model', "
            "'the optimal model MethodX', 'cutting-edge models such as MethodY and MethodX', "
            "strong models, good results, excelling in a task or covering diverse concepts. "
            "Quote the name, attribution and evaluation together. Keep praise even if another "
            "system outperforms MethodX; also report that comparison as baseline_comparison. "
            "Design intentions alone are not praise. For experimental prose reporting a tested "
            "combination such as MethodX + ModuleY, prioritize method_adoption or extension. "
            "Never report only criticism when the combination was tested. Quote the experimental "
            "sentence including any decline. Preserve the lower score in an anchored condition "
            "or separate criticism when supported. Do not credit combined scores to MethodX alone. "
            "Ignore metric tables, symbol strings and unanchored pronouns. "
            "For a located paper with only background or explanatory prose, you MUST return "
            "at least one background_mention with a verbatim target sentence and full locator. "
            "Use empty claims only for unreadable evidence. Use finding: null if unsure. Allowed labels: "
            + json.dumps(LABELS, ensure_ascii=False)
            + ". Assess all visible evidence, including caveats. A baseline is comparison. "
              "If the read text supports only baseline_comparison or background_mention and "
              "available_sections contains a comparison, experiments, results or discussion "
              "section, set expand_section to the best matching supplied title verbatim "
              "(e.g. Model Comparison) and explain why. "
              "For an attributed future plan or background citation, return background_mention "
              "with the verbatim clause that mentions the target. For example, quote the "
              "whole 'We could extend our dataset with questions from ...' clause including "
              "the target citation when present. Use background_mention instead of empty claims, "
              "extension, or resource_reuse for such future plans. "
              "For a group of parallel citations, quote the clause and complete citation group "
              "as background_mention; do not assign a shared or ambiguous assessment to one work. "
              "Give no claim for uncertain or ambiguously attributed evidence. Identify the "
              "target work in the local claim. Never infer an individual author's endorsement. "
              "Final check: do not use the observation itself as a condition. For example, an appositive "
              'rating requires "finding": null, "conditions": [], not null fields inside an object.'
        )
        content = {"target_work_id": paper_pair[0], "citing_work_id": paper_pair[1],
                   "fragments": fragments, "available_sections": sections}
        body = {"model": self.model, "temperature": 0, "response_format": {"type": "json_object"},
                "messages": [{"role": "system", "content": instruction},
                             {"role": "user", "content": json.dumps(content, ensure_ascii=False)}]}
        req = request.Request(self.endpoint, data=json.dumps(body).encode(),
                              headers={"Content-Type": "application/json"})
        req.add_unredirected_header("Authorization", f"Bearer {self.api_key}")
        try:
            with self._opener.open(req, timeout=self.timeout) as response:
                if audit is not None:
                    audit["http_status"] = getattr(response, "status", None)
                wire = json.loads(self._read_response(response, audit))
        except error.HTTPError as exc:
            with exc:
                if audit is not None:
                    audit["http_status"] = exc.code
                    try:
                        self._read_response(exc, audit)
                    except (OSError, HTTPException):
                        pass  # The HTTP status is still available if the error body cannot be read.
            raise ValueError(f"Model endpoint returned HTTP {exc.code}") from exc
        except (TimeoutError, error.URLError) as exc:
            raise ValueError(f"Model request failed: {exc}") from exc
        try:
            content = wire["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Missing chat completion message content") from exc
        if not isinstance(content, str):
            raise ValueError("Expected chat completion text")
        fenced = re.fullmatch(r"\s*```(?:json)?[^\S\n]*\n(.*?)\n[ \t]*```\s*", content, re.I | re.S)
        proposal = json.loads(fenced[1] if fenced else content)
        if (not isinstance(proposal, dict) or not isinstance(proposal.get("claims"), list)
                or "expand_section" not in proposal
                or not isinstance(proposal["expand_section"], (str, type(None)))
                or not isinstance(proposal.get("reason"), str)
                or not all(isinstance(c, dict) and isinstance(c.get("conditions"), list)
                           and "description" not in c
                           and {"fragment_id", "quote", "locator", "label"} <= c.keys()
                           for c in proposal["claims"])):
            raise ValueError("Missing or invalid assessment proposal fields")
        return proposal
