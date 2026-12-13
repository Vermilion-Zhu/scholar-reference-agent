"""Remove the configured model credential from diagnostics and JSON artifacts."""

import json
import re


def _json_character_pattern(char: str) -> str:
    # JSON can escape any character as UTF-16 code units, including ASCII.
    # Repeated backslashes also match an escape inside a nested JSON string.
    hex_units = char.encode("utf-16-be", errors="surrogatepass").hex()
    unicode_escape = "".join(r"\\+u(?i:" + hex_units[i:i + 4] + ")"
                             for i in range(0, len(hex_units), 4))
    alternatives = [unicode_escape]
    short_escape = json.dumps(char, ensure_ascii=False)[1:-1]
    if char == "/":
        short_escape = r"\/"
    if short_escape.startswith("\\") and short_escape != char:
        alternatives.append(r"\\+" + re.escape(short_escape[1:]))
    alternatives.append(re.escape(char))
    return "(?:" + "|".join(alternatives) + ")"


class Redactor:
    def __init__(self, api_key: str = ""):
        if not api_key:
            self._pattern = None
            return
        quoted = (repr(api_key), ascii(api_key))
        spellings = {api_key, *quoted, *(value[1:-1] for value in quoted)}
        alternatives = ["".join(map(_json_character_pattern, spelling))
                        for spelling in sorted(spellings, key=len, reverse=True)]
        self._pattern = re.compile("|".join(alternatives))

    def text(self, value: str) -> str:
        return self._pattern.sub("[REDACTED]", value) if self._pattern else value

    def document(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(k): self.document(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.document(item) for item in value]
        return value
