"""Validate a proposal against its exact text, grammatical scope, target and stance."""

import re
from dataclasses import dataclass

from .contexts import EvidenceRejected, QuoteSpan

SUPPORT = {"explicit_praise", "method_adoption", "resource_reuse", "extension"}
DESCRIPTIONS = {"baseline_comparison": "将目标工作用于对比", "background_mention": "提及目标工作",
                "explicit_praise": "报告了正面评价", "criticism": "指出了局限",
                "method_adoption": "采用了目标方法", "resource_reuse": "复用了目标资源",
                "extension": "完成了对目标工作的扩展"}


def words(pattern):
    return re.compile(r"\b(?:" + pattern + r")\b", re.I)


# Vocabularies identify predicates, not subjects or final labels. Attribution,
# semantic role, scope and quote coverage are checked independently below.
BASELINE = words(r"(?:as (?:an? |the )?(?:baseline|comparator)|baselines?|"
                 r"(?:models|methods|systems) included in the experiment were|"
                 r"compar(?:e[ds]?|ing) (?:against|with|to))")
TEAM_COMPARISON = words(r"we\s+(?:[\w-]+ly\s+)*compar(?:e|ed)")
COMPARISON_QUALIFIER = words(r"across|using|in terms of|by|with respect to|on|for")
COMPARABLE_TARGET = words(r"comparable to(?: the)?(?: (?:[\w-]+ )?(?:model|method|approach|system))?")
ACTION = words(r"use[ds]?|using|reus(?:e[ds]?|ing)|adopt(?:s|ed|ing)?|appl(?:y|ies|ied)|"
               r"integrat(?:e[ds]?|ing)|incorporat(?:e[ds]?|ing)|extend(?:s|ed|ing)?|"
               r"expand(?:s|ed|ing)?|build(?:s)? on|built on|train(?:ed)? on|evaluat(?:e[ds]?|ing) on")
EXTEND = words(r"extend\w*|expand\w*|builds? on|built on")
REUSE = words(r"(?:re)?use[ds]?|(?:re)?using|train(?:ed)? on|evaluat(?:e[ds]?|ing) on")
ADVANTAGE = words(r"outperform(?:s|ed)?|surpass(?:es|ed)?|beat(?:s|en)?")
MODEL_NOUN = r"(?:mod-?els?|methods?|approaches|approach|systems?|baselines?|frameworks?)"
NOUN_MODIFIER = rf"(?!(?:that|which|who|where|{MODEL_NOUN})\b)[\w-]+"
MODEL_PHRASE = rf"(?:{NOUN_MODIFIER} ){{0,3}}{MODEL_NOUN}"
RATING = words(r"state[- ]of[- ]the[- ]art|SOTA|cutting[- ]edge|"
               rf"(?:optimal|strong) {MODEL_PHRASE}|"
               rf"good(?: {NOUN_MODIFIER}){{0,3}} results?|excels? in|covers? diverse")
COMBINATION = re.compile(r"\+|\bcombin(?:e[ds]?|ing)\b", re.I)
COMBINATION_DESCRIPTION = "在实验中组合使用了目标方法"
PROSE = words(r"is|are|was|were|has|have|had|can|does|do|did|requires?|uses?|relies|"
              r"leverages?|generates?|provides?|utilizes?|employs?|avoids?|defines?|"
              r"emerged|includes?|addresses|offers?|presents?|builds?|applies|introduced|"
              r"follows?|enables?|performs?|adopts?|focuses|forms?|describes?|proposed|"
              r"appears?|represents?|maps?|learns?|combines?|encodes?|consists?|evaluated|"
              r"predicts?|trains?|contains?|computes?|processes?|developed|operates?|belongs?")
MODELING_PREDICATE = re.compile(
    r"\s+(?:(?:also|[\w-]+ly)\s+)?models\s+(?!(?:and|or|in|of|for|with|is|are|was|were)\b)\w", re.I
)
POSITIVE = words(r"excellent|outstanding|superior|effective|informative|accurat(?:e|ely)|"
                 r"(?:more|highly) (?:coherent|precise|robust)|stable|robust|reliable|"
                 r"strong(?:er)?|cleanest|better|(?:high|higher|greater|improved) (?:accuracy|precision|quality)|"
                 r"(?:less|lower|reduced) (?:noise|error)|(?:reduc\w*|lower\w*) (?:the )?(?:noise|error)|"
                 r"improv(?:e[ds]?|ements?)|outperform(?:s|ed)?|surpass(?:es|ed)?|beat(?:s|en)?")
NEGATIVE = words(r"inferior|worse|poor(?:ly)?|underperform\w*|struggl\w*|fail\w*|inaccurat\w*|"
                 r"conflat\w*|underestimat\w*|overestimat\w*|overlook\w*|miss(?:es|ed)?|"
                 r"limitation[s]?|noisy|higher (?:error|noise)|lower (?:accuracy|precision)|"
                 r"less (?:informative|accurate|effective|coherent)|outperformed|surpassed|beaten|"
                 r"excessively (?:focus\w* on|rel(?:y|ies|ied|ying) on|emphasi[sz]\w*)|overemphasi[sz]\w*|"
                 r"costly|time-intensive|includ\w* low[- ]relevance|dilut\w* (?:the )?focus")
MENTION = words(r"cit(?:e[ds]?|ing)|mention\w*|discuss\w*|introduc\w*|address\w*|propos\w*|"
                r"describ\w*|review\w*|stud(?:y|ies|ied)")
NEGATE = words(r"never|without|not|(?:did|do|does|was|were|is|are|have|has|had)n[’']t|"
               r"(?:declin\w*|refus\w*) to|(?:decid\w*|opt\w*) against|refrain\w* from|no use of")
FUTURE = words(r"could|may|might|would|will|shall|potentially|(?:next|upcoming) (?:release|version|year)|"
               r"(?:aim|intend|plan|hope|propose)\w* to|(?:expected|slated|scheduled|designed) to|"
               r"yet to|future (?:work|research)")
CONSIDERING = re.compile(r"\bconsider(?:s|ed|ing)?\s+(?:[\w-]+ly\s+)*$", re.I)
REPORTED = words(r"disput\w*|challeng\w*|refut\w*|question\w*|doubt\w*|reject\w*|"
                 r"according to|claim(?:s|ed)? that|is claimed to")
REPORT_VERB = r"(?:report\w*|stat(?:e[ds]?|ing)|argu\w*|assert\w*|claim\w*|found|show\w*|observ\w*|demonstrat\w*)"
THIRD_PARTY = words(r"(?:earlier|previous|prior|existing|other) (?:\w+ )?"
                    r"(?:work|research|stud(?:y|ies)|papers?|authors?|researchers?)|others?|they")
THIRD_PARTY_REPORT = re.compile(
    rf"\b(?P<subject>et al\.|[\w-]+)\s+(?:(?:has|have|had)\s+)?{REPORT_VERB}\s+that\b", re.I)
PRIOR_REPORT = re.compile(rf"{THIRD_PARTY.pattern}\s+(?:(?:has|have|had)\s+)?{REPORT_VERB}\b", re.I)
PASSIVE_AUX = re.compile(r"\b(?:was|were|is|are|been|be|being)\s+(?:(?:[\w-]+ly|well|and|or)\s+)*$", re.I)
CITING_ACTOR = words(r"we|i|our|this (?:work|study|paper|experiment|approach|system)")
COMPETITOR_JOIN = r"(?:and|or|with|versus|vs\.?)"
COMPETING_METHOD = words(r"(?:a|an|another|other|prior|previous|existing|competing|alternative) "
                         r"(?:[\w-]+ ){0,2}(?:baselines?|comparators?|methods?|approaches?|models?|systems?)|"
                         rf"{COMPETITOR_JOIN}\s+(?:[\w-]+\s+){{0,3}}"
                         rf"(?:alternatives?|versions?|variants?|comparators?|{MODEL_NOUN})")
SENTENCES = re.compile(r"(?<!et al)(?<!e\.g)(?<!i\.e)(?<!Fig)(?<!\bvs)[.!?](?=\s|$)|\n\s*\n|•|"
                       r"(?<=\))\s+(?=The |We |[A-Z][\w-]+[’']s )")
CLAUSES = re.compile(r"\s*;\s*|,\s+(?:which|whose|who)\s+|,?\s+(?:but|whereas|while|so(?: that)?|although|however)\s+|"
                     r",?\s+and\s+(?=(?:we|they|our|future|in future|will|could|may|might|would|"
                     r"aim|plan|intend|did not|do not|(?:re)?use[ds]?|adopt(?:s|ed)?|extend(?:ed|s)?|"
                     r"compar(?:e|ed|es)|cit(?:e|ed|es)|mention(?:ed|s)?)\b)|"
                     r"(?P<subject_join>,?\s+and\s+)(?=(?:[\w-]+\s+){1,4}(?:is|are|was|were|has|have|had|"
                     r"achieved|fails?|failed|performed|produced|reduced|yielded)\b)", re.I)
LIST_INTRO = re.compile(r"\b(?:such as|including|like)\b\s*|:\s*", re.I)
PRONOUN = re.compile(r"^\s*(?:it|this (?:method|approach|model)|the model)\b", re.I)
EXPERIMENT = words(r"(?:(?:another|other|separate|different|second|first|next|unrelated) "
                   r"(?:experiment|evaluation|analysis|trial|task|study)|"
                   r"(?:experiment|trial|study|task) (?:\d+|[a-z](?=[.:, ])))")
COLLECTIVE = words(r"throughout this (?:study|experiment|trial)|(?:every|each|all) (?:models?|methods?|systems?|measurements?|experiments?|trials?)|"
                   r"(?:models|methods|systems) (?:\([^)]*\) )?(?:which|that)|(?:across|among) (?:all|the) models")
TRIAL_ID = words(r"(?:experiment|trial|study|task)\s+(?:\d+|[A-Z])")
GROUPED_CITATION = re.compile(
    r"\[\s*\d+(?:\s*[,;–-]\s*\d+)+\s*\]|\([^();]+;\s*[^()]+\)"
)
CITATION_YEAR = re.compile(r"\b(?:18|19|20)\d{2}[a-z]?\s*$", re.I)
NUMBERED_REFERENCE = re.compile(r"(?<![\w.])([1-9]\d{0,2})\.\s+(?=[A-Z][\w'’-]+,)")


def _citation_groups(text):
    return [match for match in GROUPED_CITATION.finditer(text)
            if match[0].startswith("[")
            or all(CITATION_YEAR.search(entry) or re.fullmatch(r"\s*[A-Z]\s*", entry)
                   for entry in match[0][1:-1].split(";"))]


def _numbered_background_aliases(frag):
    """Recover a joined PDF citation when its own bibliography entry names the method."""
    marker = frag["citation_marker"].strip()
    if not re.fullmatch(r"[A-Za-z][\w-]+", marker):
        return ()
    title = re.compile(rf"\.\s+{re.escape(marker)}\s*[:.]", re.I)
    entries = NUMBERED_REFERENCE.split(frag.get("matched_reference", ""))
    return tuple(marker + number for number, entry in zip(entries[1::2], entries[2::2]) if title.search(entry))


def names_for(frag, aliases):
    marker = " ".join(frag["citation_marker"].split())
    names = {" ".join(alias.split()) for alias in aliases}
    if not _citation_groups(marker):
        names.add(marker)
        # A citation marker can be just a year reference. Recover the named
        # method from a "Year. Name: subtitle" bibliography entry.
        if marker.startswith(("(", "[")):
            title = re.search(r"\b(?:19|20)\d{2}[a-z]?\.\s+([A-Z][\w-]{3,}):", frag.get("matched_reference", ""))
            if title:
                names.add(title[1])
    annotated = re.fullmatch(r"([^()]+?)\s+(\([^()]+\))", marker)
    if annotated:
        names.update(annotated.groups())
    for name in tuple(names):
        if ":" in name and not name.lower().startswith(("doi:", "openalex:", "arxiv:", "s2:", "http:", "https:")):
            names.add(name.split(":", 1)[0])
    forms = [re.escape(name.strip()).replace(r"\-", r"[-‐‑ ]?").replace(r"\ ", r"\s+")
             for name in sorted(names, key=len, reverse=True) if name.strip()]
    return re.compile(r"(?:(?<!\w)|(?=\[))(?:" + "|".join(forms) + r")(?!\w)" if forms else r"(?!)", re.I)


@dataclass(frozen=True)
class Clause:
    begin: int
    end: int
    sentence: int
    sentence_end: int


def _ranges(text, begin, end, separator, grouped=()):
    for separator_match in separator.finditer(text, begin, end):
        if any(group.start() <= separator_match.start() < group.end() for group in grouped):
            continue
        if separator_match.lastgroup == "subject_join":
            # A list of names before "and" has no predicate of its own.
            left = text[begin:separator_match.end()]
            left = re.sub(r"^\s*(?:in|on|for|during|under)\s+[^,;]+,\s*", "", left, flags=re.I)
            if _named_list(LIST_INTRO.split(left)[-1]):
                continue
        if begin < separator_match.start():
            yield begin, separator_match.start()
        begin = separator_match.end()
    if begin < end:
        yield begin, end


def _clauses(text):
    rows = []
    grouped = _citation_groups(text)
    for start, end in _ranges(text, 0, len(text), SENTENCES, grouped):
        # Fronted concessions end before the main clause's subject.
        concession = re.match(r"\s*(?:while|although|whereas|though)\b[^,;]*,\s*", text[start:end], re.I)
        segments = [(start, end)] if not concession else [(start, start+concession.end()),
                                                          (start+concession.end(), end)]
        for a, b in segments:
            for left, right in _ranges(text, a, b, CLAUSES, grouped):
                if text[left:right].strip():
                    rows.append(Clause(left, right, start, end))
    return rows


def _unique_antecedent(text, names):
    if not names.search(text) or _citation_groups(text):
        return False
    # A corpus following "on" is not another method. Explicit competitors,
    # comparable noun phrases and other named systems preclude pronoun resolution.
    remainder = names.sub("", text)
    if "+" in remainder or re.search(r"\bcombin(?:ed?|ing)\b", remainder, re.I):
        return False
    remainder = re.sub(r"\bon\s+(?:the\s+)?(?:[A-Z][\w-]*\s*)+(?:dataset|corpus|benchmark)?", "", remainder)
    return not COMPETING_METHOD.search(remainder) and not re.search(
        r"\b(?:with|against|versus|alongside)\s+\w|"
        r"\b(?!(?:We|The|Our|This|After|Using|Having|For|Following)\b)[A-Z][\w-]*", remainder)


def _subject_frame(prefix, target, antecedent):
    """Text between target subject and cue; None means the cue modifies a different entity."""
    hits = list(target.finditer(prefix))
    if hits:
        before = prefix[:hits[-1].start()]
        if _excluded(prefix, hits[-1]) or re.search(r"\bcombin(?:ed?|ing)\s+$", before, re.I):
            return None
        bridge = prefix[hits[-1].end():]
        citation = re.match(r"\s*\(([^();]+)\)", bridge)
        if citation and CITATION_YEAR.search(citation[1]):
            bridge = bridge[citation.end():]
    else:
        subject = PRONOUN.match(prefix)
        if not subject or not _unique_antecedent(antecedent, target):
            return None
        bridge = prefix[subject.end():]
    bridge = re.sub(rf"^\s*,\s*(?:an?|the) {RATING.pattern}\s*(?:{MODEL_NOUN})?\s*,", "", bridge, flags=re.I)
    if re.search(r"[,;•()+]|\b(?:who|whose|which|rather than|than|unlike|instead|versus|compared|against|"
                 r"inferior|worse|by|despite|although|whereas)\b", bridge, re.I):
        return None
    if re.search(r"\b[A-Z][\w-]*", bridge) or len(bridge.split()) > 14:
        return None
    return bridge


def _evaluation_at(label, text, cue, names, antecedent, inherited_subject):
    prefix = text[:cue.start()]
    frame = _subject_frame(prefix, names, antecedent)
    if frame is None:
        # Two observations can share the same subject across coordinated verb
        # phrases, including when the short quote covers only the second one.
        continuation = re.search(r",?\s+and\s+(?:also\s+)?(?:contain(?:ed|s)?|"
                                 r"show(?:ed|s)?|achieve[ds]?|produce[ds]?|had|has)\s+$", prefix, re.I)
        if continuation and _subject_frame(prefix[:continuation.start()], names, antecedent) is not None:
            frame = prefix[continuation.end():]
    # Subject elision in a coordinated predicate ("Target was precise, but
    # occasionally missed ..."). Inheritance never crosses a sentence break.
    if frame is None and inherited_subject and not names.search(prefix):
        if re.fullmatch(r"\s*(?:(?:and|also|is|was|has|had|remains|occasionally|sometimes|often|still|"
                        r"significantly|systematically|consistently)\s+)*",
                        prefix, re.I):
            frame = ""
    passive_loss = ADVANTAGE.fullmatch(cue[0]) and PASSIVE_AUX.search(prefix)
    if frame is not None:
        if passive_loss:
            return label == "criticism"
        if (NEGATE.search(frame) or FUTURE.search(frame)
                or re.search(r"\b(?:less|poorly)\s*$", frame, re.I)):
            return False
        if label == "explicit_praise":
            if NEGATIVE.search(frame):
                return False
            # In "Target or an improved variant", the modifier rates the rival.
            if re.search(rf"\b{COMPETITOR_JOIN}\s+(?:an?|the)\s+$", prefix, re.I):
                return False
            # An adjective immediately qualifying a different named system is
            # not a predicate of the earlier target.
            modifier_object = re.match(r"\s+([A-Z][\w-]*)\b", text[cue.end():])
            if modifier_object and not ADVANTAGE.fullmatch(cue[0]) and not names.fullmatch(modifier_object[1]):
                return False
        if label == "criticism" and ADVANTAGE.fullmatch(cue[0]):
            return False
        return True
    # Judgments whose target is the object, e.g. "strong results obtained by Target".
    suffix = text[cue.end():]
    attribution = re.match(r"(?:[\w -]{0,45}?)\b(?:produced|achieved|obtained) by\s+", suffix, re.I)
    if label == "explicit_praise" and attribution and names.match(suffix, attribution.end()):
        return True
    # The object of "A outperformed B" is the disadvantaged method.
    return bool(label == "criticism" and ADVANTAGE.fullmatch(cue[0]) and names.match(suffix.lstrip()))


def _action_object(text, cue, names, antecedent):
    after = text[cue.end():].lstrip()
    after = re.sub(r"^(?:(?:the|a|an)\s+)?(?:(?:method|model|benchmark|dataset|"
                   r"data|questions|resources?|code|protocol)\s+(?:from|of|in|by)\s+)?", "", after, flags=re.I)
    if names.match(after):
        return True
    noun = re.match(r"(?:method|model|benchmark|dataset|resource|approach)\s+", after, re.I)
    if noun and names.match(after, noun.end()):
        return True
    before = text[:cue.start()]
    if any(re.fullmatch(r"(?:[’']s\s+\w+)?\s+(?:is|was|were|has been|had been|"
                        r"was not|is not)\s*", before[m.end():], re.I) for m in names.finditer(before)):
        return True
    if re.match(r"(?:it|its|this (?:method|model|dataset)|the same (?:method|dataset))\b", after, re.I):
        return _unique_antecedent(antecedent + " " + before, names)
    return False


def _reported_claim(prefix, clause):
    return (REPORTED.search(prefix) or PRIOR_REPORT.search(prefix)
            or any(m["subject"].lower() not in {"we", "i"} for m in THIRD_PARTY_REPORT.finditer(prefix))
            or re.search(r"\baccording to\b", clause, re.I))


EXCLUDED_TARGET = re.compile(
    r"\b(?:instead of|rather than|unlike|excluding|except(?: for)?|other than)\s+(?:(?:the|a|an)\s+)?$", re.I)


def _excluded(text, target):
    prefix = text[:target.start()]
    if target[0].startswith(("(", "[")):
        prefix = re.sub(r"[\w-]+\s*$", "", prefix)
    return EXCLUDED_TARGET.search(text[:target.start()]) or EXCLUDED_TARGET.search(prefix)


def _table(text):
    if "|" in text or len(re.findall(r"/(?:LEFT|RIGHT)?CIRCLE", text, re.I)) >= 2:
        return True
    # Flattened PDF tables lose their column separators. Look for repeated
    # score columns rather than counting years inside bibliographic citations.
    cells = re.findall(r"(?<![\w.])[+-]?\d+(?:\.\d+)?%?(?![\w.])", text)
    return (len(cells) >= 3 and len(cells) * 5 >= len(text.split()) and not _prose(text)
            or len(re.findall(r"\b\d+\.\d+\s+\d+\.\d+\b", text)) >= 2
            or len(re.findall(r"\b\w+\s*#\s*\d+\s*:", text)) >= 2)


def _prose(text):
    return bool(PROSE.search(re.sub(r"(?<=[a-z])-(?=[a-z])", "", text)))


def _named_list(prefix):
    """Only names, individual references and list separators may precede the target."""
    return re.fullmatch(r"(?:[A-Z][\w-]*(?:\s*\([^();]*\d{4}[a-z]?\))?(?:,\s*(?:and\b\s*)?|\s+and\b\s*))*",
                        prefix.strip())


def _rated_target(local, cue, targets):
    prefix = local[:cue.start()]
    if NEGATE.search(prefix) or FUTURE.search(prefix) or _reported_claim(prefix, local):
        return False
    for target in targets:
        if target.end() <= cue.start():
            bridge = local[target.end():cue.start()]
            if re.fullmatch(r"\s*(?:\([^();]*\d{4}[a-z]?\)\s*)?(?:,\s*|"
                            r"(?:(?:is|was|remains|achieves?|achieved|obtained|yields?|produces?)\s+)?)"
                            r"(?:(?:an?|the)\s+)?", bridge, re.I):
                return True
        elif cue.end() <= target.start():
            bridge = local[cue.end():target.start()].strip()
            if (not re.match(r"excels? in|covers? diverse", cue[0], re.I)
                    and re.fullmatch(r"(?:of|by|\(|(?:the )?(?:model|method|approach))?", bridge, re.I)):
                return True
            # The rated noun must introduce the list directly. A following
            # predicate may instead list the systems' outputs or comparators.
            listing = LIST_INTRO.split(bridge, maxsplit=1)
            if len(listing) != 2 or not _named_list(listing[1]):
                continue
            head = listing[0].rstrip(" ,")
            if not head or re.fullmatch(MODEL_PHRASE, head, re.I):
                return True
            if (re.fullmatch(r"excels? in", cue[0], re.I)
                    and re.fullmatch(rf"{NOUN_MODIFIER}(?: {NOUN_MODIFIER}){{0,3}}", head, re.I)):
                return True
    return False


def _combination(local, targets, a, b):
    if NEGATE.search(local) or FUTURE.search(local) or _reported_claim(local, local):
        return False
    for target in targets:
        if not a <= target.start() < target.end() <= b:
            continue
        before, after = local[:target.start()], local[target.end():b]
        if re.match(r"\s*\+\s*[A-Za-z][\w-]*", after):
            if (re.search(r"\bwe\s+(?:also\s+)?(?:evaluat|test|train|implement|run|us|compar|benchmark)"
                          r"\w*\s+(?:the\s+)?$", before, re.I)
                    or re.search(r"\b(?:score|value|accuracy|performance|result|metric)\b.*\b\d", before, re.I)
                    or re.search(r"\b(?:achieve[ds]?|scored?|obtained|yielded|was (?:tested|evaluated))\b",
                                 after, re.I)):
                return True
        if (re.search(r"\bcombin(?:e[ds]?|ing)\s+$", before, re.I)
                and re.match(r"\s+with\s+[\w-]+", after, re.I)
                and (re.search(r"\bwe\s+(?:also\s+)?combin(?:e|ed)\s+$", before, re.I) or
                     re.search(r"\b(?:yielded|achieved|improved|reduced|resulted)\b", after, re.I))):
            return True
    return False


def combination_sentence(text, span):
    """Keep any within-sentence tradeoff attached to the combined system."""
    row = next(r for r in _clauses(text) if span.start < r.end and span.end > r.begin)
    return text[row.sentence:row.sentence_end].strip()


def _label_in_clause(frag, row, span, label, names, prior):
    text = frag["context"]
    local = text[row.begin:row.end]
    if _table(text[row.sentence:row.sentence_end]):
        return None
    a = max(span.start-row.begin, 0)
    b = min(span.end-row.begin, len(local))
    same_sentence = prior is not None and prior.sentence == row.sentence
    antecedent = text[prior.sentence:prior.end] if prior else ""
    inherited = same_sentence and _unique_antecedent(antecedent, names)
    if same_sentence and not inherited and not _citation_groups(antecedent):
        subject = names.match(antecedent.lstrip())
        if subject:
            description = antecedent.lstrip()[subject.end():]
            inherited = bool(re.fullmatch(
                rf"\s*(?:\([^();]*\d{{4}}[a-z]?\)\s*)?(?:,|is|was|remains)\s+(?:an?|the) "
                rf"{RATING.pattern}(?: {MODEL_NOUN})?", description, re.I))
    groups = _citation_groups(local)
    if label == "background_mention" and (MENTION.search(local) or _prose(local)):
        marker = " ".join(frag["citation_marker"].split()).strip("()").casefold()
        for group in groups:
            if not a <= group.start() < group.end() <= b:
                continue
            if group[0].startswith("["):
                if re.sub(r"\s+", "", marker) == re.sub(r"\s+", "", group[0]):
                    return label, DESCRIPTIONS[label]
                continue
            citation = " ".join(group[0][1:-1].split()).casefold()
            entries = [entry.strip() for entry in citation.split(";")]
            if marker in entries or marker == citation or any(names.fullmatch(entry) for entry in entries):
                return label, DESCRIPTIONS[label]
    if groups:
        return None
    selected = local[a:b]
    targets = [m for m in names.finditer(local) if not _excluded(local, m)]
    selected_target = any(a <= m.start() and m.end() <= b for m in targets)
    local_target = bool(targets)
    if label in {"method_adoption", "extension"} and _combination(local, targets, a, b):
        return label, COMBINATION_DESCRIPTION
    if label == "explicit_praise":
        for cue in RATING.finditer(local, a, b):
            if _rated_target(local, cue, targets):
                return label, DESCRIPTIONS[label]
    comparison = TEAM_COMPARISON.search(local)
    if comparison and label == "baseline_comparison":
        qualifier = COMPARISON_QUALIFIER.search(local, comparison.end())
        participants_end = qualifier.start() if qualifier else len(local)
        if any(comparison.end() <= target.start() < participants_end
               and (a <= comparison.start() < b or a <= target.start() < b) for target in targets):
            return label, DESCRIPTIONS[label]
    comparable = COMPARABLE_TARGET.search(local)
    if comparable and label == "baseline_comparison" and any(
            not local[comparable.end():target.start()].strip() and comparable.end() <= target.start()
            and (a <= comparable.start() < b or a <= target.start() < b) for target in targets):
        return label, DESCRIPTIONS[label]
    if label == "baseline_comparison":
        for cue in ADVANTAGE.finditer(local, a, b):
            if (PASSIVE_AUX.search(local[:cue.start()])
                    and _evaluation_at("criticism", local, cue, names, antecedent, inherited)):
                return label, DESCRIPTIONS[label]
            for target in targets:
                if cue.end() <= target.start():
                    bridge = local[cue.end():target.start()].strip()
                    listing = re.fullmatch(r"(?:[\w-]+\s+){0,3}(?:models|methods|systems)\s*\((.*)", bridge)
                    if not bridge or listing and _named_list(listing[1]):
                        return label, DESCRIPTIONS[label]
    base = BASELINE.search(local)
    if (base and local_target and label not in {"explicit_praise", "criticism"}
            and (BASELINE.search(selected) or ACTION.search(selected)
                 or label == "baseline_comparison" and selected_target)):
        return "baseline_comparison", DESCRIPTIONS["baseline_comparison"]
    if label == "baseline_comparison":
        return None
    if label == "background_mention" and local_target and (
            MENTION.search(selected) or selected_target and (MENTION.search(local) or _prose(selected))
            or any(a <= target.start() and MODELING_PREDICATE.match(local, target.end(), b) for target in targets)):
        return label, DESCRIPTIONS[label]
    if label in {"explicit_praise", "criticism"}:
        cue_pattern = POSITIVE if label == "explicit_praise" else NEGATIVE
        for cue in cue_pattern.finditer(local):
            if not a <= cue.start() < cue.end() <= b:
                continue
            if _reported_claim(local[:cue.start()], local):
                continue
            if _evaluation_at(label, local, cue, names, antecedent, inherited):
                return label, DESCRIPTIONS[label]
        return None
    for cue in ACTION.finditer(local):
        if not (a <= cue.start() < cue.end() <= b or label == "background_mention" and selected_target):
            continue
        prefix = local[:cue.start()]
        if _reported_claim(prefix, local):
            continue
        # Non-completion is determined on the governing predicate, including
        # modals/refusals even when the proposal's quote omits its auxiliaries.
        refusal = NEGATE.search(prefix)
        prospective = (FUTURE.search(prefix) or re.search(r"\bnext year\b", local, re.I)
                       or cue[0].lower().endswith("ing") and CONSIDERING.search(prefix))
        if refusal or prospective:
            implied_object = re.match(r"\s+(?:it\b|its\b|(?:the|this) (?:benchmark|dataset|model|method)\b)",
                                      local[cue.end():], re.I)
            if local_target or (implied_object and _unique_antecedent(antecedent, names)):
                return ("background_mention", "明确表示未采用目标工作" if refusal else "提出未来使用或扩展的设想")
            continue
        if (label == "resource_reuse" and not REUSE.fullmatch(cue[0])
                or label == "extension" and not EXTEND.fullmatch(cue[0])
                or label == "method_adoption" and EXTEND.fullmatch(cue[0])):
            continue
        citing_action = (CITING_ACTOR.search(prefix) or PASSIVE_AUX.search(prefix)
                         or not prefix.strip() and (same_sentence and CITING_ACTOR.search(antecedent)
                                                   or CITING_ACTOR.search(local[cue.end():])))
        if label in SUPPORT and citing_action and _action_object(local, cue, names, antecedent):
            return label, DESCRIPTIONS[label]
    return None


def classify(frag, span, label, aliases=()):
    """Check the anchored predicate, allowing local context for non-supporting labels."""
    if not isinstance(label, str):
        raise ValueError(f"Invalid label type: {type(label).__name__}")
    if label not in DESCRIPTIONS:
        raise ValueError(f"Unknown citation label: {label}")
    text = frag["context"]
    if not (0 <= span.start < span.end <= len(text) and text[span.start:span.end] == span.exact_text):
        raise ValueError("Invalid claim offsets")
    if label == "background_mention":
        aliases = (*aliases, *_numbered_background_aliases(frag))
    names = names_for(frag, aliases)
    found = set()
    rows = _clauses(text)
    hit_sentences = set()
    for i, row in enumerate(rows):
        if span.start >= row.end or span.end <= row.begin:
            continue
        hit_sentences.add(row.sentence)
        value = _label_in_clause(frag, row, span, label, names, rows[i-1] if i else None)
        if value is not None:
            found.add(value)
    if len(found) != 1 or len(hit_sentences) != 1:
        raise EvidenceRejected("Quoted predicate cannot be uniquely attributed to the target")
    return found.pop()


def candidate_claims(frag, aliases=()):
    """Suggest exact spans using the same clause and predicate analysis as the verifier."""
    text = frag["context"]
    result = []
    seen = set()
    for row in _clauses(text):
        raw = text[row.begin:row.end]
        start = row.begin + len(raw) - len(raw.lstrip())
        end = row.begin + len(raw.rstrip(" ,.;:"))
        if end <= start:
            continue
        local = text[start:end]
        for pattern, label in ((BASELINE, "baseline_comparison"), (ADVANTAGE, "baseline_comparison"),
                               (TEAM_COMPARISON, "baseline_comparison"),
                               (COMPARABLE_TARGET, "baseline_comparison"), (NEGATIVE, "criticism"),
                               (RATING, "explicit_praise"), (POSITIVE, "explicit_praise"),
                               (COMBINATION, "extension"), (ACTION, "method_adoption"),
                               (MENTION, "background_mention")):
            cue = pattern.search(local)
            if not cue:
                continue
            if pattern == ACTION:
                if EXTEND.fullmatch(cue[0]):
                    label = "extension"
                elif REUSE.fullmatch(cue[0]) and re.search(r"\b(?:benchmark|dataset|data|resource|evaluation|reused?)\b", local, re.I):
                    label = "resource_reuse"
            clip = start
            # Quote the predicate phrase when the full subject/auxiliary is
            # available in context. This keeps long method names out of short quotes.
            if label in {"explicit_praise", "criticism"}:
                copula = re.search(r"\b(?:is|are|was|were|remains?)\s+$", local[:cue.start()], re.I)
                if not copula:
                    copula = re.search(r"\b(?:is|are|was|were)\s+(?=even\s+$)", local[:cue.start()], re.I)
                if copula:
                    clip += copula.end()
            span = QuoteSpan(clip, end, text[clip:end])
            try:
                actual = classify(frag, span, label, aliases)[0]
            except ValueError:
                continue
            key = (actual, span.start, span.end)
            if key not in seen:
                result.append((span, actual))
                seen.add(key)
    return result


def _claim_clauses(frag, span, label, aliases):
    rows = _clauses(frag["context"])
    hits = [(i, row) for i, row in enumerate(rows) if span.start < row.end and row.begin < span.end]
    if len(hits) <= 1:
        return [row for _, row in hits]
    names = names_for(frag, aliases)
    labels = (label,) if label is not None else DESCRIPTIONS
    attributed = []
    for i, row in hits:
        prior = rows[i-1] if i else None
        judgments = (_label_in_clause(frag, row, span, candidate, names, prior) for candidate in labels)
        if any(judgment is not None and judgment[0] in labels for judgment in judgments):
            attributed.append(row)
    return attributed


def _document_distance(condition, claim):
    cond_page, claim_page = condition.get("page"), claim.get("page")
    if cond_page is not None and claim_page is not None:
        return cond_page - claim_page, 1
    cond_para, claim_para = condition.get("paragraph"), claim.get("paragraph")
    if cond_page is None and claim_page is None and cond_para is not None and claim_para is not None:
        return cond_para - claim_para, 2
    return None, 0


TEMPERATURE_SETTING = re.compile(
    r"\b(?:room|ambient)\s+temperature\b|(?<![\w.])[+-]?\d+(?:\.\d+)?\s*"
    r"(?:kelvins?|K|(?:degrees?\s+)?(?:Celsius|Fahrenheit)|°\s*[CF])(?!\w)", re.I)
NUMERIC_SETTING = re.compile(r"\b(?:at|under)\s+([+-]?\d+(?:\.\d+)?)\s*([a-zµμ%]+)(?!\w)", re.I)


def _conflicting_settings(condition, outcome):
    def temperatures(text):
        return {re.sub(r"\s+|degrees?", "", match[0].lower()).replace("kelvins", "k")
                .replace("kelvin", "k").replace("celsius", "°c").replace("fahrenheit", "°f")
                .replace("ambienttemperature", "roomtemperature")
                for match in TEMPERATURE_SETTING.finditer(text)}

    supplied, explicit = temperatures(condition), temperatures(outcome)
    if supplied and explicit and not supplied.issubset(explicit):
        return True
    actual = {(value, unit.lower()) for value, unit in NUMERIC_SETTING.findall(outcome)}
    return any(any(unit.lower() == existing_unit and value != actual_value
                   for actual_value, existing_unit in actual)
               for value, unit in NUMERIC_SETTING.findall(condition))


def condition_applies(condition_frag, condition_span, target_frag, claim_span, visible, *, label=None, aliases=()):
    """Connect scope by local target, common experiment or an adjacent setup."""
    if condition_frag["version_id"] != target_frag["version_id"]:
        return False
    if condition_frag["locator"]["section"] != target_frag["locator"]["section"]:
        return False
    local, result = condition_frag["context"], target_frag["context"]
    cp, tp = condition_span.start, claim_span.start
    if local[cp:condition_span.end] != condition_span.exact_text or result[tp:claim_span.end] != claim_span.exact_text:
        return False
    row = next((r for r in _clauses(local) if r.begin <= cp < r.end), None)
    target_rows = _claim_clauses(target_frag, claim_span, label, aliases)
    if row is None or not target_rows or condition_span.end > row.end + 1:
        return False
    setup = local[row.sentence:row.sentence_end]
    condition_clause = local[row.begin:row.end]
    if NEGATE.search(condition_clause[:condition_span.end - row.begin]):
        return False
    names = names_for(target_frag, aliases)
    same = condition_frag["fragment_id"] == target_frag["fragment_id"]
    target_row = target_rows[0]
    tp = max(tp, target_row.begin)
    if same:
        if any(row.sentence == target.sentence for target in target_rows):
            return row in target_rows
        lo, hi = sorted((cp, tp))
        between = result[lo:hi]
    else:
        distance, limit = _document_distance(condition_frag["locator"], target_frag["locator"])
        if distance is None or abs(distance) > limit:
            return False
        if any(_conflicting_settings(condition_clause, result[target.begin:target.end]) for target in target_rows):
            return False
        if distance == 0:
            order = {f["fragment_id"]: n for n, f in enumerate(visible)}
            distance = order[condition_frag["fragment_id"]] - order[target_frag["fragment_id"]]
        between = local[cp:] + result[:tp] if distance < 0 else result[tp:] + local[:cp]
    # Outside its own clause, a modifier of another observed outcome cannot
    # become a setup statement simply because both outcomes name the same model.
    if POSITIVE.search(condition_clause) or NEGATIVE.search(condition_clause):
        return False
    if re.search(r"\b(?:when|whenever|while|during|provided that|only if)\b",
                 local[row.begin:condition_span.end], re.I):
        return False
    trial_ids = {m[0].lower() for m in TRIAL_ID.finditer(condition_clause)}
    if trial_ids:
        result_clause = result[target_row.begin:target_row.end]
        return len(trial_ids) == 1 and trial_ids == {m[0].lower() for m in TRIAL_ID.finditer(result_clause)}
    if EXPERIMENT.search(between) or EXPERIMENT.search(setup):
        return False
    if names.search(condition_clause):
        return True
    if same and cp > tp:
        # A following unlabelled measurement can qualify a result only if it
        # refers back to this trial and is immediately adjacent to that result.
        return bool(words(r"this (?:trial|experiment|study)|these measurements").search(setup) and
                    len(list(_ranges(between, 0, len(between), SENTENCES))) <= 2)
    # A setup introducing the compared population governs subsequent observations
    # until an experiment switches. Generic study descriptions may precede the
    # explicit scope in an adjacent sentence.
    if COLLECTIVE.search(setup):
        return True
    next_sentence = next((r for r in _clauses(local) if r.sentence > row.sentence), None)
    if next_sentence and not EXPERIMENT.search(local[row.sentence:next_sentence.sentence_end]):
        return bool(COLLECTIVE.search(local[next_sentence.sentence:next_sentence.sentence_end]))
    return False
