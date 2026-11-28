"""
urlparse_utils.py  --  split a raw URL string into clean named parts.

WHY THIS FILE EXISTS
    Both the rule engine (heuristics.py) and the feature extractor
    (features.py) need the same URL pieces. Writing the parsing ONCE here
    means training (Colab) and prediction (Flask) can never disagree.

DATA FLOW
    IN : a raw string from the user, e.g. "paypal.secure.evil.top/login?x=1"
    OUT: a ParsedURL object (see below) with host, path, domain, etc.

    Called by: features.extract_features(), features.vectorize(),
               features.model_input(), heuristics.run_rules(), hybrid.py
    Calls    : only Python's standard library (no internet, no installs)

WHAT CHANGED IN THIS VERSION (all of these change feature values -> RETRAIN)
    1. A leading "www." is stripped from the host (it is not evidence either
       way, and Tranco hosts never have it, so keeping it skewed predictions).
    2. The scheme check now only looks at the START of the string, so
       "example.com/r?u=https://evil.com" is parsed correctly.
    3. Two-part suffixes (co.in, ac.in, gov.in, com.au, ...) are detected by a
       rule (2-letter country code + a known second-level label) instead of a
       tiny hard-coded list, so "mail.iitr.ac.in" has domain "iitr".
    4. Backslashes before the query are treated as "/" (browsers do this).
    5. Unicode hosts are converted to punycode so has_punycode can see them.
    6. Single-label hosts ("localhost") no longer get suffix == domain.

DEBUGGING TIP
    If a feature or rule looks wrong, test the parser first in Colab/terminal:
        from engine.urlparse_utils import parse_url
        print(parse_url("http://user@evil.com:8080/a/b?c=1"))
"""
import ipaddress
import re
from dataclasses import dataclass
from urllib.parse import urlsplit

# A real scheme at the very start: letters, then letters/digits/+/./-, then "://"
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
# Browsers silently delete tab / CR / LF inside URLs
_DROP_CHARS = dict.fromkeys(map(ord, "\t\r\n"))

# Second-level labels used under country codes: "co" in "co.uk", "ac" in "ac.in".
# A host ending in <2-letter ccTLD> preceded by one of these has a 2-part suffix.
# This is still not the full Public Suffix List, but it covers the common cases
# (gov.in, ac.in, nic.in, edu.au, co.za, com.br ...) without any dependency, so
# Colab and Flask always parse identically.
CC_SECOND_LEVEL = {"co", "com", "ac", "edu", "gov", "org", "net", "nic", "res",
                   "mil", "ne", "or", "go", "gob", "sch", "ltd", "plc", "me"}


@dataclass
class ParsedURL:
    """A simple container holding the pieces of one URL.

    Example for  "http://user@a.b.paypal.co.uk:8080/x/y?q=1":
        raw       = the original text typed by the user
        scheme    = "http"
        userinfo  = "user"            (text before the '@')
        host      = "a.b.paypal.co.uk"   (lower-case, no leading "www.")
        port      = 8080
        path      = "/x/y"
        query     = "q=1"
        subdomain = "a.b"             (left of the main domain)
        domain    = "paypal"          (the main registered name)
        suffix    = "co.uk"           (the ending: .com, .co.uk, ...)
        is_ip     = False             (True if host is an IP address)
    """
    raw: str
    host: str
    port: int | None
    path: str
    query: str
    userinfo: str
    scheme: str
    subdomain: str
    domain: str
    suffix: str
    is_ip: bool

    @property
    def registered_domain(self) -> str:
        """'paypal.co.uk' for the example above; the whole host for IPs and
        single-label hosts (nothing sensible to register)."""
        if self.is_ip or not self.domain or not self.suffix:
            return self.host
        return f"{self.domain}.{self.suffix}"


def _is_ip(host: str) -> bool:
    """Return True if `host` is an IP address, including disguised ones.

    IN : host string such as "192.168.1.5" or "3232235777" or "0xC0A80101"
    OUT: True / False
    Why: attackers hide IPs as one big decimal or hex number; browsers still
         open them, so we must detect those too.
    """
    try:
        ipaddress.ip_address(host.strip("[]"))
        return True
    except ValueError:
        pass
    try:
        if host.lower().startswith("0x"):
            return 0 <= int(host, 16) <= 0xFFFFFFFF
        return host.isdigit() and 0 <= int(host) <= 0xFFFFFFFF
    except ValueError:
        return False


def _suffix_len(labels: list) -> int:
    """How many trailing labels form the public suffix (1 or 2)."""
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in CC_SECOND_LEVEL:
        return 2
    return 1


def _normalize(raw: str) -> str:
    """Make the raw string look like a URL a browser would understand."""
    url = raw.strip().translate(_DROP_CHARS)

    # Browsers treat "\" as "/" before the query/fragment starts
    m = re.search(r"[?#]", url)
    cut = m.start() if m else len(url)
    url = url[:cut].replace("\\", "/") + url[cut:]

    if url.startswith("//"):                 # protocol-relative "//host/path"
        return "http:" + url
    if not _SCHEME_RE.match(url):            # no scheme at the START -> add one
        return "http://" + url
    return url


def parse_url(raw: str) -> ParsedURL:
    """Main function of this file: raw URL string -> ParsedURL.

    IN : raw (str)  e.g. "example.com/login"  (scheme is optional)
    OUT: ParsedURL
    Raises ValueError for malformed input such as "http://[::1" (callers catch it).
    """
    parts = urlsplit(_normalize(raw))        # may raise ValueError
    netloc = parts.netloc                    # e.g. "user@host.com:8080"

    # Browsers treat the text after the LAST '@' as host:port
    userinfo, _, hostport = netloc.rpartition("@")

    try:
        port = parts.port                    # None if no port written
    except ValueError:                       # e.g. "host:abc"
        port = None

    host = (parts.hostname or hostport.split(":")[0]).lower().rstrip(".")

    # Unicode host -> punycode ("xn--...") so lookalike detection works
    if host and not host.isascii():
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            pass

    ip = _is_ip(host)

    # "www." carries no signal; drop it (but keep hosts like "www.com")
    if not ip and host.startswith("www.") and host.count(".") >= 2:
        host = host[4:]

    subdomain = domain = suffix = ""
    if not ip and host:
        labels = host.split(".")
        if len(labels) == 1:                 # "localhost", "intranet"
            domain = labels[0]
        else:
            n = _suffix_len(labels)
            suffix = ".".join(labels[-n:])
            domain = labels[-n - 1]
            subdomain = ".".join(labels[:-n - 1])

    return ParsedURL(raw, host, port, parts.path, parts.query, userinfo,
                     parts.scheme.lower(), subdomain, domain, suffix, ip)
