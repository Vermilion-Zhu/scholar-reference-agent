"""组员 B：全文获取与引用定位。

输入 works.json（代表作信息）与 candidates.json（A 产出的论文对），
查找施引论文的公开版本，下载并缓存，抽取正文，定位文中对代表作的提及，
并与文末参考文献条目匹配，输出 interface-v1 约定的 contexts.json。

第三方的检索接口不在这里调用：本模块只负责「拿到全文之后」的事情。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pypdf
import requests
from bs4 import BeautifulSoup
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

SCHEMA_VERSION = "1.0"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE = REPO_ROOT / ".cache" / "fulltext"
USER_AGENT = "scholar-reference-agent/0.1 (course project)"

# ACL Anthology 的 DOI 前缀，用于反推正式 PDF 地址
ACL_DOI_PREFIX = "10.18653/v1/"


@dataclass
class FetchedFile:
    url: str
    path: Path
    sha256: str
    retrieved_at: str
    content_type: str


@dataclass
class PageText:
    page: int
    text: str


@dataclass
class VersionCandidate:
    version_id: str
    kind: str
    url: str
    format: str


@dataclass
class Mention:
    page: int
    start: int
    end: int
    quote: str
    alias: str
    marker: str | None = None  # 作者-年份回查命中的原始引用标记


@dataclass
class ReferenceHit:
    page: int
    text: str
    method: str  # title（按题名核对）或 author_year（按作者年份核对）


def _retryable(error: Exception) -> bool:
    """只在网络抖动和服务端错误时重试；404 之类的地址错误重试没有意义。"""
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return error.response.status_code >= 500 or error.response.status_code == 429
    return isinstance(error, (requests.ConnectionError, requests.Timeout))


@retry(
    retry=retry_if_exception(_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=8),
    reraise=True,
)
def _download(url: str) -> requests.Response:
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    return response


def _suffix(url: str, content_type: str) -> str:
    low = url.lower()
    if low.endswith(".pdf") or "application/pdf" in content_type:
        return ".pdf"
    if "html" in content_type:
        return ".html"
    if "xml" in content_type:
        return ".xml"
    return ".bin"


def fetch(url: str, cache_dir: Path = DEFAULT_CACHE, force: bool = False) -> FetchedFile:
    """下载并缓存一个公开版本。命中缓存时不发外部请求。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]
    meta_path = cache_dir / f"{key}.json"

    if not force and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cached = cache_dir / meta["file"]
        if cached.exists():
            return FetchedFile(url, cached, meta["sha256"], meta["retrieved_at"], meta["content_type"])

    response = _download(url)
    body = response.content
    content_type = response.headers.get("Content-Type", "")
    path = cache_dir / f"{key}{_suffix(url, content_type)}"
    path.write_bytes(body)
    retrieved_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    meta = {
        "url": url,
        "file": path.name,
        "sha256": hashlib.sha256(body).hexdigest(),
        "retrieved_at": retrieved_at,
        "content_type": content_type,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return FetchedFile(url, path, meta["sha256"], retrieved_at, content_type)


def resolve_versions(paper: dict) -> list[VersionCandidate]:
    """把 Paper.versions 与 ids 里能反推的公开入口合并成待尝试列表。"""
    versions: list[VersionCandidate] = []
    seen: set[str] = set()

    def add(version_id: str, kind: str, url: str | None, fmt: str) -> None:
        if not url or url in seen:
            return
        seen.add(url)
        versions.append(VersionCandidate(version_id, kind, url, fmt))

    for index, version in enumerate(paper.get("versions") or [], start=1):
        add(
            version.get("version_id") or f"given-{index}",
            version.get("kind") or "unknown",
            version.get("url"),
            version.get("format") or "unknown",
        )

    ids = paper.get("ids") or {}
    arxiv_id = ids.get("arxiv")
    if arxiv_id:
        add(f"arxiv:{arxiv_id}", "preprint", f"https://arxiv.org/pdf/{arxiv_id}", "pdf")

    doi = str(ids.get("doi") or "").lower()
    if doi.startswith(ACL_DOI_PREFIX):
        slug = doi.split(ACL_DOI_PREFIX, 1)[1]
        add(f"doi:{doi}", "published", f"https://aclanthology.org/{slug}.pdf", "pdf")

    return versions


def extract_pages(path: Path) -> list[PageText]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = pypdf.PdfReader(str(path))
        return [PageText(index + 1, (page.extract_text() or "").strip()) for index, page in enumerate(reader.pages)]
    if suffix in {".html", ".htm"}:
        soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
            tag.decompose()
        # 用空行分段，便于给 HTML 正文标注段落号
        return [PageText(1, soup.get_text("\n\n").strip())]
    raise ValueError(f"暂不支持的正文格式：{path.name}")


def aliases_for(paper: dict) -> list[str]:
    """题名全称和冒号前的简称，后续用于正文提及检索。"""
    title = (paper.get("title") or "").strip()
    aliases: list[str] = []
    if not title:
        return aliases
    aliases.append(title)
    short = title.split(":", 1)[0].strip()
    if len(short) >= 4 and short.lower() != title.lower():
        aliases.append(short)
    return aliases


def _normalized(text: str) -> tuple[str, list[int]]:
    """去掉大小写、空格和连接符的归一化文本，并保留到原文的字符位置映射。

    这样 AntiLeakBench 与 AntiLeak-Bench、跨行的 FASTopic 都能命中，
    同时还能把命中位置还原回原文取短引。
    """
    chars: list[str] = []
    positions: list[int] = []
    for position, char in enumerate(text):
        lowered = char.lower()
        if lowered.isalnum():
            chars.append(lowered)
            positions.append(position)
    return "".join(chars), positions


SECTION_RE = re.compile(
    r"^((?:\d{1,2}(?:\.\d+)*)|(?:[A-Z](?:\.\d+)*))\s+([A-Z][A-Za-z0-9 ,:\-]{2,60})$", re.M
)
INSIDE_WORD_RE = re.compile(r"(?<=\w)(?=\w)")


def _is_heading(title: str) -> bool:
    title = title.strip()
    return len(title.split()) <= 8 and ". " not in title and not title.endswith(("-", "."))


def _is_sentence_stop(text: str, position: int) -> bool:
    char = text[position]
    if char not in ".?!":
        return False
    if char == ".":
        if text[position + 1:position + 2].isdigit():
            return False  # 小节编号或小数，如 4.3
        if text[max(0, position - 2):position].lower() == "al":
            return False  # et al. 的缩写点
    return True


def _sentence_span(text: str, start: int, end: int, radius: int) -> tuple[int, int]:
    """以提及为中心截取句子，半径切入词内时向外补全该词。"""
    left = 0
    cursor = start
    while True:
        index = max(text.rfind(".", 0, cursor), text.rfind("?", 0, cursor), text.rfind("!", 0, cursor))
        if index < 0:
            break
        if not _is_sentence_stop(text, index):
            cursor = index
            continue
        left = index + 1
        break

    search_from = min(len(text), end + 25)
    right = len(text)
    for position in range(search_from, len(text)):
        if _is_sentence_stop(text, position):
            right = position + 1
            break

    # 先排除标题，避免标题跨过短引半径时只有 context 识别到它。
    for match in SECTION_RE.finditer(text, left, start):
        if _is_heading(match.group(2)):
            left = match.end()

    left = max(left, start - radius)
    right = min(right, end + radius)
    while INSIDE_WORD_RE.match(text, left):
        left -= 1
    while INSIDE_WORD_RE.match(text, right):
        right += 1
    return left, right


def _render_span(text: str, left: int, right: int) -> str:
    chunk = text[left:right]
    chunk = re.sub(r"-\s*\n\s*", "-", chunk)  # 保留连字符，避免把断行词硬拼错
    return " ".join(chunk.split())


def _snippet(text: str, start: int, end: int, radius: int) -> str:
    left, right = _sentence_span(text, start, end, radius)
    return _render_span(text, left, right)


def _overlap_ratio(a: tuple[int, int], b: tuple[int, int]) -> float:
    intersection = max(0, min(a[1], b[1]) - max(a[0], b[0]))
    shorter = min(a[1] - a[0], b[1] - b[0])
    return intersection / shorter if shorter else 0.0


def _is_prose(quote: str, has_marker: bool = False) -> bool:
    """过滤表格行与项目符号列表，它们不适合作为引用语境证据。

    带显式引用标记的短句仍然保留，避免 "We use FASTopic as backbone [12]." 这类
    短句被误删。
    """
    if "•" in quote:
        return False
    if len(quote) < (25 if has_marker else 40):
        return False
    letters = sum(char.isalpha() for char in quote)
    digits = sum(char.isdigit() for char in quote)
    total = letters + digits
    return total > 0 and digits / total <= 0.35


def _mention_aliases(aliases: list[str]) -> list[str]:
    """去掉被其他别名包含的长别名，避免同一处提及重复计数。"""
    normalized = {alias: _normalized(alias)[0] for alias in aliases}
    result: list[str] = []
    for alias, needle in normalized.items():
        if not needle:
            continue
        if any(needle != other and other in needle for other in normalized.values()):
            continue
        result.append(alias)
    return result


def find_mentions(pages: list[PageText], aliases: list[str]) -> list[Mention]:
    needles = {alias: _normalized(alias)[0] for alias in _mention_aliases(aliases)}
    mentions: list[Mention] = []
    for page in pages:
        normalized_text, positions = _normalized(page.text)
        for alias, needle in needles.items():
            cursor = normalized_text.find(needle)
            while cursor != -1:
                start = positions[cursor]
                end = positions[cursor + len(needle) - 1] + 1
                mentions.append(Mention(page.page, start, end, _snippet(page.text, start, end, 400), alias))
                cursor = normalized_text.find(needle, cursor + 1)
    return mentions


AUTHOR_YEAR_TOKEN_RE = re.compile(
    r"([A-Z][A-Za-z'’\-]+)(?:\s+et\s+al\.?)?(?:\s+and\s+[A-Z][A-Za-z'’\-]+)?,"
    r"\s*((?:19|20)\d{2})([a-z]?)"
)
PAREN_CITATION_RE = re.compile(r"\([^()]*\b(?:19|20)\d{2}[a-z]?[^()]*\)")
NUMBER_RE = re.compile(r"\[(\d+(?:\s*[-–,]\s*\d+)*)\]")


def find_markers(quote: str) -> list[str]:
    """抽取正文里的引用标记，保留多文献括号如 (Zhu et al., 2024; Wu et al., 2025)。"""
    markers = [
        match.group(0)
        for match in PAREN_CITATION_RE.finditer(quote)
        if AUTHOR_YEAR_TOKEN_RE.search(match.group(0))
    ]
    markers.extend(match.group(0) for match in NUMBER_RE.finditer(quote))
    return markers


def _marker_parts(marker: str) -> tuple[str, str] | None:
    match = AUTHOR_YEAR_TOKEN_RE.search(marker)
    if not match:
        return None
    return match.group(1), match.group(2) + match.group(3)


def _target_author_year(paper: dict) -> tuple[str, str] | None:
    authors = paper.get("authors") or []
    year = paper.get("publication_year")
    if not authors or year is None:
        return None
    name = (authors[0].get("name") or "").strip()
    if not name:
        return None
    surname = name.split(",", 1)[0].strip() if "," in name else name.split()[-1]
    return surname, str(year)


def _target_author_years(paper: dict) -> list[tuple[str, str]]:
    """同时接受正式发表年和最早公开年，兼容预印本与正式版引用。"""
    target = _target_author_year(paper)
    if target is None:
        return []
    years = {target[1]}
    first_public_date = paper.get("first_public_date")
    if isinstance(first_public_date, str) and len(first_public_date) >= 4:
        years.add(first_public_date[:4])
    return [(target[0], year) for year in sorted(years)]


def _marker_matches_target(marker: str, targets: list[tuple[str, str]], reference: ReferenceHit) -> bool:
    for surname, year in targets:
        for token in AUTHOR_YEAR_TOKEN_RE.finditer(marker):
            if token.group(1).lower() != surname.lower() or token.group(2) != year:
                continue
            suffix = token.group(3)
            if not suffix or f"{year}{suffix}" in reference.text:
                return True
    return False


REFERENCE_HEADING_RE = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s*)?(References|Bibliography)\s*:?\s*$", re.M | re.I
)


def _reference_pages(pages: list[PageText]) -> list[PageText]:
    for index, page in enumerate(pages):
        # 参考文献不会出现在封面页；允许编号标题和大写标题
        if index >= 1 and REFERENCE_HEADING_RE.search(page.text):
            return pages[index:]
    return pages[max(0, len(pages) - max(3, len(pages) // 5)):]


APPENDIX_RE = re.compile(r"^\s*([A-Z])\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,3})\s*$", re.M)


def _reference_region(pages: list[PageText]) -> tuple[int, int, int] | None:
    """返回参考文献区（起始页, 结束页, 结束页内的终止偏移）。

    参考文献后面可能紧跟附录，附录内容仍算正文，需要把边界切出来。
    """
    start_index = None
    for index, page in enumerate(pages):
        if index >= 1 and REFERENCE_HEADING_RE.search(page.text):
            start_index = index
            break
    if start_index is None:
        return None

    for page in pages[start_index:]:
        match = APPENDIX_RE.search(page.text)
        if match:
            return pages[start_index].page, page.page, match.start()
    return pages[start_index].page, pages[-1].page, len(pages[-1].text)


def _in_reference_region(page: int, offset: int, region: tuple[int, int, int] | None) -> bool:
    if region is None:
        return False
    start_page, end_page, end_offset = region
    if page < start_page or page > end_page:
        return False
    if page < end_page:
        return True
    return offset < end_offset


def find_marker_mentions(
    pages: list[PageText],
    target_paper: dict,
    reference: ReferenceHit,
    region: tuple[int, int, int] | None,
) -> list[Mention]:
    """正文没写论文名称时，用第一作者姓氏和发表年回查已核对的参考文献。"""
    targets = _target_author_years(target_paper)
    if not targets:
        return []

    mentions: list[Mention] = []
    for page in pages:
        for match in PAREN_CITATION_RE.finditer(page.text):
            if _in_reference_region(page.page, match.start(), region):
                continue
            marker = match.group(0)
            if not _marker_matches_target(marker, targets, reference):
                continue
            start, end = match.span()
            mentions.append(
                Mention(page.page, start, end, _snippet(page.text, start, end, 400), marker, marker)
            )
    return mentions


def _reference_text(text: str, alias_start: int, alias_end: int) -> str:
    """从命中的题名向前找到年份和作者段首，向后截到条目末尾。"""
    window_start = max(0, alias_start - 300)
    year = None
    for match in re.finditer(r"\b(?:19|20)\d{2}[a-z]?\.", text[window_start:alias_start]):
        year = window_start + match.start()
    if year is None:
        left = max(0, alias_start - 200)
    else:
        authors_end = max(text.rfind(". ", 0, year), text.rfind(".\n", 0, year))
        if authors_end < 0:
            left = max(0, year - 250)
        else:
            entry_start = max(text.rfind(". ", 0, authors_end), text.rfind(".\n", 0, authors_end))
            left = entry_start + 2 if entry_start >= 0 else max(0, authors_end - 250)
            left = max(left, alias_start - 400)
    stop = text.find(".", alias_end)
    right = stop + 1 if stop != -1 else min(len(text), alias_end + 120)
    return _render_span(text, left, right)


def find_reference_entry(pages: list[PageText], aliases: list[str], marker: str | None = None) -> ReferenceHit | None:
    """在文末参考文献里核对目标论文条目。

    先按题名近似匹配（优先），再按引用标记的姓氏与年份回退。
    """
    reference_pages = _reference_pages(pages)
    needles = [alias for alias in _mention_aliases(aliases)]

    for page in reference_pages:
        normalized_text, positions = _normalized(page.text)
        for alias in needles:
            needle = _normalized(alias)[0]
            cursor = normalized_text.find(needle)
            if cursor == -1:
                continue
            start = positions[cursor]
            end = positions[cursor + len(needle) - 1] + 1
            return ReferenceHit(page.page, _reference_text(page.text, start, end), "title")

    parts = _marker_parts(marker) if marker else None
    if parts is None:
        return None
    surname, year = parts
    for page in reference_pages:
        pattern = re.compile(rf"\b{re.escape(year)}\b")
        for match in pattern.finditer(page.text):
            window = page.text[max(0, match.start() - 300):match.start() + 300]
            if surname.lower() in window.lower():
                return ReferenceHit(page.page, " ".join(window.split()), "author_year")
    return None


def _heading_at(text: str, offset: int) -> str | None:
    heading: str | None = None
    for match in SECTION_RE.finditer(text, 0, min(len(text), offset + 40)):
        if _is_heading(match.group(2)):
            heading = f"{match.group(1)} {match.group(2).strip()}"
    return heading


def _last_heading(text: str) -> str | None:
    heading: str | None = None
    for match in SECTION_RE.finditer(text):
        if _is_heading(match.group(2)):
            heading = f"{match.group(1)} {match.group(2).strip()}"
    return heading


def _section_for(page_text: dict[int, str], page: int, offset: int) -> str | None:
    """先找本页标题，找不到就往前翻页，标题会跨页延续。"""
    heading = _heading_at(page_text[page], offset)
    if heading:
        return heading
    for earlier in range(page - 1, 0, -1):
        heading = _last_heading(page_text[earlier])
        if heading:
            return heading
    return None


def _section_start(text: str, offset: int) -> int:
    """返回提及之前最近一个章节标题的结束位置，用于计算段落号。"""
    start = 0
    for match in SECTION_RE.finditer(text, 0, min(len(text), offset + 40)):
        if _is_heading(match.group(2)):
            start = match.end()
    return start


def _paragraph_index(text: str, offset: int) -> int:
    """HTML 正文以空行分段，返回提及在所属章节内从 1 开始的段落号。"""
    start = _section_start(text, offset)
    return text.count("\n\n", start, offset) + 1


def _empty_item(target_work_id: str, citing_work_id: str | None, status: str, detail: str) -> dict:
    return {
        "target_work_id": target_work_id,
        "citing_work_id": citing_work_id,
        "status": status,
        "versions": [],
        "fragments": [],
        "detail": detail,
    }


def check_pair(target_paper: dict, candidate: dict, max_fragments: int = 8) -> dict:
    """对一条论文对执行：取全文 → 抽正文 → 找提及 → 核对参考文献。"""
    citing_paper = candidate.get("citing_paper") or {}
    target_work_id = candidate.get("target_work_id") or target_paper.get("work_id")
    citing_work_id = citing_paper.get("work_id")
    versions = resolve_versions(citing_paper)

    if not versions:
        return _empty_item(target_work_id, citing_work_id, "full_text_unavailable", "没有可用于获取全文的公开版本或标识。")

    item = _empty_item(target_work_id, citing_work_id, "citation_not_located", "")
    pages: list[PageText] | None = None
    used: VersionCandidate | None = None
    used_path: Path | None = None
    download_errors: list[str] = []
    parse_errors: list[str] = []

    for version in versions:
        try:
            fetched = fetch(version.url)
        except Exception as error:  # 下载失败时继续尝试下一个公开版本
            download_errors.append(f"{version.url}（{type(error).__name__}: {error}）")
            continue

        item["versions"].append(
            {"version_id": version.version_id, "kind": version.kind, "url": version.url, "format": version.format}
        )
        try:
            parsed = extract_pages(fetched.path)
        except Exception as error:  # 已下载但解析失败，记录版本后继续换版本
            parse_errors.append(f"{version.url}（{type(error).__name__}: {error}）")
            continue

        total_chars = sum(len(page.text) for page in parsed)
        if total_chars < 500:
            parse_errors.append(f"{version.url}（正文仅 {total_chars} 个字符）")
            continue

        pages = parsed
        used = version
        used_path = fetched.path
        break

    if pages is None or used is None:
        if parse_errors:
            item["status"] = "parse_failed"
            detail = "已下载公开版本但解析失败：" + "；".join(parse_errors)
            if download_errors:
                detail += "；另有下载失败：" + "；".join(download_errors)
        else:
            item["status"] = "full_text_unavailable"
            detail = "所有公开版本均未取得正文：" + "；".join(download_errors)
        item["detail"] = detail
        return item

    aliases = aliases_for(target_paper)
    region = _reference_region(pages)
    mentions = [
        mention
        for mention in find_mentions(pages, aliases)
        if not _in_reference_region(mention.page, mention.start, region)
    ]
    reference = find_reference_entry(pages, aliases)
    if not mentions and reference is not None:
        mentions = find_marker_mentions(pages, target_paper, reference, region)
    if not mentions:
        item["detail"] = f"正文可读（{len(pages)} 页），但未检索到目标论文名称或可核对的作者-年份引用标记。"
        return item
    if reference is None or not reference.text:
        item["detail"] = (
            f"正文可读（{len(pages)} 页），找到 {len(mentions)} 处候选引用位置，"
            "但未能在参考文献中核对到对应条目。"
        )
        return item

    page_text = {page.page: page.text for page in pages}
    targets = _target_author_years(target_paper)

    def matched_marker(mention: Mention, markers: list[str]) -> str | None:
        if mention.marker:
            return mention.marker
        if targets:
            for marker in markers:
                if _marker_matches_target(marker, targets, reference):
                    return marker
        return markers[0] if len(markers) == 1 else None

    fragments: list[dict] = []
    accepted_spans: dict[int, list[tuple[int, int]]] = {}
    is_html = used_path is not None and used_path.suffix.lower() in {".html", ".htm"}
    marker_mentions = sum(
        1 for mention in mentions if matched_marker(mention, find_markers(mention.quote))
    )

    def build_fragment(mention: Mention) -> dict:
        text = page_text[mention.page]
        markers = find_markers(mention.quote)
        return {
            "fragment_id": f"F{len(fragments) + 1:03d}",
            "version_id": used.version_id,
            "quote": mention.quote,
            "citation_marker": matched_marker(mention, markers) or mention.alias,
            "matched_reference": reference.text,
            "locator": {
                "page": mention.page,
                "section": _section_for(page_text, mention.page, mention.start),
                "paragraph": _paragraph_index(text, mention.start) if is_html else None,
            },
            "context": _snippet(text, mention.start, mention.end, 700),
        }

    for mention in sorted(mentions, key=lambda m: (m.page, m.start)):
        text = page_text[mention.page]
        if not _is_prose(mention.quote, bool(find_markers(mention.quote))):
            continue
        span = _sentence_span(text, mention.start, mention.end, 400)
        if any(_overlap_ratio(span, other) > 0.6 for other in accepted_spans.get(mention.page, [])):
            continue
        accepted_spans.setdefault(mention.page, []).append(span)
        fragments.append(build_fragment(mention))
        if len(fragments) >= max_fragments:
            break

    if not fragments:
        # 表格或列表里的提及都被过滤时，保留最长的一条原文，避免 located 却没有证据
        fragments.append(build_fragment(max(mentions, key=lambda m: len(m.quote))))

    item["status"] = "located"
    marker_note = (
        f"候选位置中 {marker_mentions} 处带显式引用标记"
        if marker_mentions
        else "未发现显式引用标记，按已核对的正文名称与参考文献条目匹配"
    )
    item["fragments"] = fragments
    item["detail"] = (
        f"共 {len(pages)} 页；找到 {len(mentions)} 处候选引用位置，保留 {len(fragments)} 段正文证据，{marker_note}；"
        f"参考文献条目在第 {reference.page} 页按{'题名' if reference.method == 'title' else '作者年份'}核对。"
    )
    return item


def locate_citations(
    works: dict,
    candidates: dict,
    *,
    max_per_work: int | None = None,
    max_fragments: int = 8,
) -> dict:
    """按 candidates.json 逐对产出 contexts.json，超出预算的对标记 not_checked_budget。"""
    targets = {item["paper"]["work_id"]: item["paper"] for item in works.get("items", [])}
    candidate_items = candidates.get("items") or []
    selected: set[int] | None = None
    if max_per_work is not None:
        # 按 A 给出的 priority 选预算内的论文对，而不是依赖文件里的排列顺序
        ranked: dict[str, list[tuple[int, int]]] = {}
        for index, candidate in enumerate(candidate_items):
            priority = candidate.get("priority")
            rank = priority if isinstance(priority, int) else 10**9
            ranked.setdefault(candidate.get("target_work_id"), []).append((rank, index))
        selected = {
            index
            for entries in ranked.values()
            for _, index in sorted(entries)[: max(0, max_per_work)]
        }
    items: list[dict] = []

    for index, candidate in enumerate(candidate_items):
        target_id = candidate.get("target_work_id")
        target_paper = targets.get(target_id)
        if target_paper is None:
            raise ValueError(f"candidates.json 中的 target_work_id 未在 works.json 中出现：{target_id}")

        if selected is not None and index not in selected:
            items.append(
                _empty_item(
                    target_id,
                    (candidate.get("citing_paper") or {}).get("work_id"),
                    "not_checked_budget",
                    f"已达到每篇代表作 {max_per_work} 次全文核查预算。",
                )
            )
            continue

        item = check_pair(target_paper, candidate, max_fragments)
        pair_index = len(items) + 1
        for fragment in item["fragments"]:
            # 单个论文对内的 F001 需加上对序号，保证整次运行唯一
            fragment["fragment_id"] = f"F{pair_index:03d}-{fragment['fragment_id'][1:]}"
        items.append(item)

    return {"schema_version": SCHEMA_VERSION, "run_id": candidates.get("run_id") or "local", "items": items}
