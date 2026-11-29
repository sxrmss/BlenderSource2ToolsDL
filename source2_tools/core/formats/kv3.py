"""KeyValues3 (KV3) text parser + serializer, tuned for ModelDoc ``.vmdl`` files.

Pure python, no dependencies (3.9 compatible, imports fine in mayapy).

Data model (all plain python so documents can be edited freely):

* object  -> ``dict`` (insertion order == file order; keys are ``str``)
* array   -> ``list``
* string  -> ``str``
* int     -> ``int``
* float   -> :class:`KFloat` (a ``float`` subclass that remembers its original text so
  e.g. ``0.000008`` / ``1e-05`` are written back exactly; arithmetic yields plain floats)
* bool    -> ``bool``; null -> ``None``
* typed   -> :class:`Typed` (``resource:"path"``, ``resource_name:"x"``, ``soundevent:"x"``...)
* binary blob ``#[ 01 02 ]`` -> :class:`Blob` (bytes subclass)

Public API::

    doc = kv3.load(path)            # -> Document(header, root)
    doc = kv3.loads(text)
    kv3.dump(doc, path); text = kv3.dumps(doc)
    kv3.equal(a, b)                 # structural equality (numbers compared by value)

``Document.header`` is the ``<!-- kv3 ... -->`` comment line without a trailing newline; it is
preserved verbatim.  The serializer reproduces Valve's ModelDoc layout (tab indent, ``key = `` +
brace on the next line, trailing commas in arrays, ``[  ]`` for empty arrays).
"""
from __future__ import annotations

import re
from typing import Any, List, Optional

DEFAULT_HEADER = (
    "<!-- kv3 encoding:text:version{e21c7f3c-8a33-41c5-9977-a76d3a32aa0d} "
    "format:modeldoc28:version{fb63b6ca-f435-4aa0-a2c7-c66ddc651dca} -->"
)


class KV3Error(ValueError):
    """Raised on malformed KV3 text."""


class KFloat(float):
    """float that remembers the original source text (for faithful re-serialization)."""

    __slots__ = ("text",)

    def __new__(cls, value, text: Optional[str] = None):
        obj = float.__new__(cls, value)
        obj.text = text
        return obj

    def __repr__(self) -> str:
        return self.text if self.text is not None else float.__repr__(self)


class Typed(object):
    """A flagged value such as ``resource:"models/x.vmdl"``."""

    __slots__ = ("flag", "value")

    def __init__(self, flag: str, value: Any):
        self.flag = flag
        self.value = value

    def __eq__(self, other):
        return isinstance(other, Typed) and self.flag == other.flag and self.value == other.value

    def __hash__(self):
        return hash((self.flag, str(self.value)))

    def __repr__(self):
        return "Typed(%r, %r)" % (self.flag, self.value)


class Blob(bytes):
    """Binary blob (``#[ AA BB ]``)."""


class Document(object):
    def __init__(self, root: Any = None, header: Optional[str] = None):
        self.header = header if header is not None else DEFAULT_HEADER
        self.root = root if root is not None else {}

    def __eq__(self, other):
        return isinstance(other, Document) and equal(self.root, other.root)

    def __repr__(self):
        return "Document(header=%r, root=<%s>)" % (self.header[:40], type(self.root).__name__)


# --------------------------------------------------------------------------- parsing
_NUM_RE = re.compile(r"[-+]?(?:0[xX][0-9a-fA-F]+|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")
_IDENT_RE = re.compile(r"[A-Za-z_$][A-Za-z0-9_$.\-]*")
_BARE_KEY_RE = re.compile(r"[^\s=\[\]{},\"#]+")
_ESC = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'"}


class _Parser(object):
    def __init__(self, text: str):
        self.s = text
        self.i = 0
        self.n = len(text)

    # -- helpers
    def error(self, msg: str) -> KV3Error:
        line = self.s.count("\n", 0, self.i) + 1
        col = self.i - (self.s.rfind("\n", 0, self.i) + 1) + 1
        return KV3Error("%s (line %d, col %d)" % (msg, line, col))

    def skip(self) -> None:
        s, n = self.s, self.n
        i = self.i
        while i < n:
            c = s[i]
            if c in " \t\r\n\ufeff":
                i += 1
            elif c == "/" and s.startswith("//", i):
                j = s.find("\n", i)
                i = n if j < 0 else j + 1
            elif c == "/" and s.startswith("/*", i):
                j = s.find("*/", i + 2)
                if j < 0:
                    self.i = i
                    raise self.error("unterminated block comment")
                i = j + 2
            else:
                break
        self.i = i

    def peek(self) -> str:
        return self.s[self.i] if self.i < self.n else ""

    # -- grammar
    def parse_document(self) -> Document:
        header = None
        if self.s.lstrip("\ufeff").startswith("<!--"):
            start = self.s.index("<!--")
            end = self.s.find("-->", start)
            if end < 0:
                raise self.error("unterminated header comment")
            header = self.s[start:end + 3]
            self.i = end + 3
        root = self.parse_value()
        self.skip()
        if self.i < self.n:
            raise self.error("trailing data after root value")
        return Document(root, header)

    def parse_value(self) -> Any:
        self.skip()
        c = self.peek()
        if c == "{":
            return self.parse_object()
        if c == "[":
            return self.parse_array()
        if c == '"':
            return self.parse_string()
        if c == "#" and self.s.startswith("#[", self.i):
            return self.parse_blob()
        if c == "":
            raise self.error("unexpected end of input, value expected")
        m = _NUM_RE.match(self.s, self.i)
        if m and not (c.isalpha() or c == "_"):
            return self.parse_number(m)
        m = _IDENT_RE.match(self.s, self.i)
        if m:
            word = m.group(0)
            j = m.end()
            if self.s.startswith(":", j):  # typed value  flag:value
                self.i = j + 1
                return Typed(word, self.parse_value())
            self.i = j
            if word == "true":
                return True
            if word == "false":
                return False
            if word == "null":
                return None
            if word in ("inf", "nan"):
                return KFloat(float(word), word)
            raise self.error("unexpected bare word %r" % word)
        raise self.error("unexpected character %r" % c)

    def parse_number(self, m) -> Any:
        txt = m.group(0)
        self.i = m.end()
        if txt[:2].lower() in ("0x", "+0", "-0") and txt.lower().lstrip("+-").startswith("0x"):
            return int(txt, 16)
        if "." in txt or "e" in txt or "E" in txt:
            return KFloat(float(txt), txt)
        return int(txt)

    def parse_string(self) -> str:
        s = self.s
        if s.startswith('"""', self.i):
            j = s.find('"""', self.i + 3)
            if j < 0:
                raise self.error("unterminated multi-line string")
            body = s[self.i + 3:j]
            self.i = j + 3
            if body.startswith("\r\n"):
                body = body[2:]
            elif body.startswith("\n"):
                body = body[1:]
            if body.endswith("\r\n"):
                body = body[:-2]
            elif body.endswith("\n"):
                body = body[:-1]
            return body
        i = self.i + 1
        out: List[str] = []
        n = self.n
        while True:
            if i >= n:
                self.i = i
                raise self.error("unterminated string")
            c = s[i]
            if c == '"':
                break
            if c == "\\" and i + 1 < n:
                nx = s[i + 1]
                if nx in _ESC:
                    out.append(_ESC[nx])
                    i += 2
                    continue
                out.append(c)
                i += 1
                continue
            # fast path: copy run of ordinary characters
            j = i
            while j < n and s[j] not in '"\\':
                j += 1
            out.append(s[i:j])
            i = j
        self.i = i + 1
        return "".join(out)

    def parse_blob(self) -> Blob:
        end = self.s.find("]", self.i)
        if end < 0:
            raise self.error("unterminated binary blob")
        hexs = self.s[self.i + 2:end].split()
        self.i = end + 1
        try:
            return Blob(bytes(int(h, 16) for h in hexs))
        except ValueError:
            raise self.error("bad hex in binary blob")

    def parse_key(self) -> str:
        c = self.peek()
        if c == '"':
            return self.parse_string()
        m = _BARE_KEY_RE.match(self.s, self.i)
        if not m:
            raise self.error("object key expected")
        self.i = m.end()
        return m.group(0)

    def parse_object(self) -> dict:
        self.i += 1  # {
        obj: dict = {}
        while True:
            self.skip()
            c = self.peek()
            if c == "}":
                self.i += 1
                return obj
            if c == ",":
                self.i += 1
                continue
            if c == "":
                raise self.error("unterminated object")
            key = self.parse_key()
            self.skip()
            if self.peek() != "=":
                raise self.error("'=' expected after key %r" % key)
            self.i += 1
            obj[key] = self.parse_value()

    def parse_array(self) -> list:
        self.i += 1  # [
        arr: list = []
        while True:
            self.skip()
            c = self.peek()
            if c == "]":
                self.i += 1
                return arr
            if c == ",":
                self.i += 1
                continue
            if c == "":
                raise self.error("unterminated array")
            arr.append(self.parse_value())


def loads(text: str) -> Document:
    return _Parser(text).parse_document()


def load(path: str) -> Document:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return loads(f.read())


# --------------------------------------------------------------------------- serializing
_KEY_OK = re.compile(r"^[A-Za-z0-9_$.\-]+$")
_MAX_INLINE_NUMS = 64


def _fmt_float(v: float) -> str:
    if isinstance(v, KFloat) and v.text is not None:
        return v.text
    if v != v:
        return "nan"
    if v in (float("inf"), float("-inf")):
        return "inf" if v > 0 else "-inf"
    r = repr(float(v))
    if "e" in r or "E" in r:
        return r
    return r  # python repr: shortest round-trip, always contains '.' or exponent for floats


def _fmt_string(s: str) -> str:
    if "\n" in s:
        return '"""\n' + s + '\n"""'
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\t", "\\t").replace("\r", "\\r") + '"'


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _scalar(v: Any) -> Optional[str]:
    """Text of a scalar value, or None when the value needs block layout."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, float):
        return _fmt_float(v)
    if isinstance(v, int):
        return str(int(v))
    if isinstance(v, str):
        return _fmt_string(v)
    if isinstance(v, Blob):
        return "#[ " + " ".join("%02X" % b for b in v) + " ]"
    if isinstance(v, Typed):
        inner = _scalar(v.value)
        if inner is None:
            return None
        return "%s:%s" % (v.flag, inner)
    return None


def _fmt_key(k: str) -> str:
    return k if _KEY_OK.match(k) else _fmt_string(k)


def _write(v: Any, indent: int, out: List[str]) -> None:
    """Append the block form of container ``v`` (starts at current indent, no trailing newline)."""
    pad = "\t" * indent
    if isinstance(v, Typed):  # typed container: flag:{...}
        out.append(pad + v.flag + ":")
        _write_container_inline_prefix(v.value, indent, out)
        return
    if isinstance(v, dict):
        out.append(pad + "{")
        for k, val in v.items():
            _write_member(k, val, indent + 1, out)
        out.append(pad + "}")
    elif isinstance(v, (list, tuple)):
        if not v:
            out.append(pad + "[  ]")
        elif all(_is_num(x) for x in v) and len(v) <= _MAX_INLINE_NUMS:
            out.append(pad + "[ " + ", ".join(_scalar(x) for x in v) + " ]")
        else:
            out.append(pad + "[")
            for x in v:
                _write_element(x, indent + 1, out)
            out.append(pad + "]")
    else:
        raise KV3Error("cannot serialize %r" % type(v))


def _write_container_inline_prefix(v: Any, indent: int, out: List[str]) -> None:
    # rewrite last line: "flag:" + container on following lines (Valve style puts brace on same line)
    start = len(out)
    _write(v, indent, out)
    first = out[start].lstrip("\t")
    out[start - 1] = out[start - 1] + first
    del out[start]


def _write_member(key: str, val: Any, indent: int, out: List[str]) -> None:
    pad = "\t" * indent
    sc = _scalar(val)
    if sc is not None:
        out.append("%s%s = %s" % (pad, _fmt_key(key), sc))
        return
    out.append("%s%s = " % (pad, _fmt_key(key)))
    if isinstance(val, (list, tuple)) and val and all(_is_num(x) for x in val) and len(val) <= _MAX_INLINE_NUMS:
        # numeric vectors stay on the key line:  key = [ 1.0, 2.0 ]
        out[-1] = "%s%s = [ %s ]" % (pad, _fmt_key(key), ", ".join(_scalar(x) for x in val))
        return
    if isinstance(val, (list, tuple)) and not val:
        out[-1] = "%s%s = [  ]" % (pad, _fmt_key(key))
        return
    _write(val, indent, out)


def _write_element(val: Any, indent: int, out: List[str]) -> None:
    pad = "\t" * indent
    sc = _scalar(val)
    if sc is not None:
        out.append(pad + sc + ",")
        return
    _write(val, indent, out)
    out[-1] = out[-1] + ","


def dumps(doc: Any) -> str:
    """Serialize a :class:`Document` (or a bare root value) to KV3 text."""
    if isinstance(doc, Document):
        header, root = doc.header, doc.root
    else:
        header, root = DEFAULT_HEADER, doc
    out: List[str] = [header]
    sc = _scalar(root)
    if sc is not None:
        out.append(sc)
    else:
        _write(root, 0, out)
    return "\n".join(out) + "\n"


def dump(doc: Any, path: str, newline: str = "\n") -> None:
    text = dumps(doc)
    if newline != "\n":
        text = text.replace("\n", newline)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


# --------------------------------------------------------------------------- utilities
def equal(a: Any, b: Any) -> bool:
    """Structural equality; numbers compare by value, dict key order is ignored."""
    if isinstance(a, Document):
        a = a.root
    if isinstance(b, Document):
        b = b.root
    if isinstance(a, dict):
        return (isinstance(b, dict) and list(a.keys()) == list(b.keys())
                and all(equal(a[k], b[k]) for k in a))
    if isinstance(a, (list, tuple)):
        return (isinstance(b, (list, tuple)) and len(a) == len(b)
                and all(equal(x, y) for x, y in zip(a, b)))
    if isinstance(a, Typed):
        return isinstance(b, Typed) and a.flag == b.flag and equal(a.value, b.value)
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_num(a) and _is_num(b):
        return float(a) == float(b)
    return type(a) == type(b) and a == b or (isinstance(a, Blob) and isinstance(b, Blob) and bytes(a) == bytes(b))


def walk(node: Any):
    """Yield every dict node (depth first, document order)."""
    if isinstance(node, Document):
        node = node.root
    if isinstance(node, dict):
        yield node
        for v in node.values():
            for x in walk(v):
                yield x
    elif isinstance(node, (list, tuple)):
        for v in node:
            for x in walk(v):
                yield x
    elif isinstance(node, Typed):
        for x in walk(node.value):
            yield x
