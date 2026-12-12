"""HTTPS transport policy shared by the model and remote identity adapters."""

from urllib import request
from urllib.parse import urlsplit


def require_https(url: str) -> None:
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or any(char.isspace() for char in parsed.netloc)):
        raise ValueError("Remote endpoint requires an absolute HTTPS URL")
    # Accessing .port validates a supplied port's spelling and range.
    if parsed.port == 0 or parsed.netloc.endswith(":"):
        raise ValueError("Invalid HTTPS endpoint port")


class RejectRedirects(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def https_opener():
    return request.build_opener(RejectRedirects())
