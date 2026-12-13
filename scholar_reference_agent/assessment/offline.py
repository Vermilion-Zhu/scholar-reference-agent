"""Extract experimental settings from source text, independently of the paper or field."""

import re

from .contexts import original_quote
from .semantics import SENTENCES, classify, condition_applies


def background_anchor(fragments):
    """Find one uniquely locatable sentence when no stronger predicate was found."""
    for frag in fragments:
        text = frag["context"]
        for sentence in SENTENCES.split(text):
            if not sentence.strip():
                continue
            try:
                span = original_quote(sentence, text)
                label, _ = classify(frag, span, "background_mention")
            except ValueError:
                continue
            if label == "background_mention":
                return frag, span.exact_text


# Sampling population, study design, acquisition setting, and operating task.
# Each match is a proposal. The same experiment-link check also runs on online proposals.
_SETTINGS = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:extract(?:s|ed|ing)?|sample[ds]?|select(?:s|ed)?|collect(?:s|ed)?|"
    r"measure[ds]?|test(?:s|ed)?|evaluate[ds]?)\s+\d+\s+[\w-]+(?:\s+[\w-]+){0,2}?\s+"
    r"(?:from|on|in)\s+(?:the\s+)?[\w-]+(?:\s+[\w-]+){0,6}?\s+"
    r"(?:dataset|corpus|benchmark|collection|cohort)\b",
    r"\b(?:inspect|assess|measure|compare|evaluate|analy[sz]e)\s+[\w-]+(?:\s+[\w-]+){0,4}?"
    r"\s+(?:qualitatively|quantitatively|retrospectively|prospectively)\b",
    r"\b(?:under|at|above|below|with|using)\s+[+-]?\d+(?:\.\d+)?\s*"
    r"(?:%|[a-zµμ°][\w/^°µμ-]*)",
    r"\b(?:when|while)\s+[a-z]+ing(?:\s+(?!and\b|but\b|when\b|while\b)[\w-]+){1,5}",
))


def settings(fragments):
    for frag in fragments:
        for pattern in _SETTINGS:
            for match in pattern.finditer(frag["context"]):
                try:
                    span = original_quote(match[0], frag["context"])
                except ValueError:
                    # A repeated phrase cannot serve as an independently located setting.
                    continue
                yield frag, span


def linked_settings(target, claim_span, candidates, visible):
    return [
        {"fragment_id": source["fragment_id"], "locator": source["locator"], "quote": span.exact_text}
        for source, span in candidates
        if condition_applies(source, span, target, claim_span, visible)
    ]
