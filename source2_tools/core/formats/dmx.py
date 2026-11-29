"""Generic Valve DMX (datamodel exchange) reader / writer.  Pure python, stdlib only (3.7+).

Supported
---------
* READ  : binary encodings 1-9 (string dictionary handling per version, v5+ int32 indices, v9 type
          table with uint64/uint8 and array types offset by 32) and keyvalues2 text (versions 1-4,
          including the "inline element" style written by Valve's dmxconvert / Source 2).
* WRITE : keyvalues2 (encoding 1, every element top level, referenced by id) and binary 9.

Data model
----------
``Element`` has ``type`` (class name, e.g. "DmeModel"), ``name``, ``id`` (str uuid) and an *ordered* set
of attributes.  Each attribute is ``(dmx_type, value)`` where ``dmx_type`` is one of ``TYPE_NAMES`` or
``<name>_array`` and ``value`` is:

    element -> Element or None          int/uint64/uint8 -> int       float/time -> float (seconds)
    bool -> bool                        string -> str                 binary -> bytes
    color -> (r, g, b, a) ints          vector2/3/4, qangle, quaternion -> tuples of floats
    matrix -> tuple of 16 floats        *_array -> python list of the above

The "name" attribute is stored in ``Element.name`` (not in the attribute table), exactly like the
binary format does.
"""
from __future__ import annotations

import re
import struct
import uuid
from itertools import chain

__all__ = [
    "Element", "load", "save", "loads_kv2", "dumps_kv2", "structure_equal", "DmxError",
    "TYPE_NAMES",
]

TYPE_NAMES = ["", "element", "int", "float", "bool", "string", "binary", "time", "color", "vector2",
              "vector3", "vector4", "qangle", "quaternion", "matrix", "uint64", "uint8"]
_TYPE_ID = {n: i for i, n in enumerate(TYPE_NAMES) if n}
_ARRAY_OFFSET_V9 = 32     # v9: array type id = value type id + 32
_ARRAY_OFFSET_OLD = 14    # v1..v8: array type id = value type id + 14

_HEADER_RE = re.compile(rb"<!--\s*dmx\s+encoding\s+(\w+)\s+(\d+)\s+format\s+(\w+)\s+(\d+)\s*-->")


class DmxError(Exception):
    pass


# --------------------------------------------------------------------------- data model
class Element(object):
    __slots__ = ("type", "name", "id", "_attrs")

    def __init__(self, type="DmElement", name="", id=None):
        self.type = type
        self.name = name
        self.id = str(id) if id is not None else str(uuid.uuid4())
        self._attrs = {}

    # attribute access ------------------------------------------------------
    def set(self, name, dmx_type, value):
        """Set (or replace, keeping position) an attribute; returns self for chaining."""
        self._attrs[name] = (dmx_type, value)
        return self

    def get(self, name, default=None):
        a = self._attrs.get(name)
        return default if a is None else a[1]

    def type_of(self, name):
        a = self._attrs.get(name)
        return None if a is None else a[0]

    def __getitem__(self, name):
        return self._attrs[name][1]

    def __contains__(self, name):
        return name in self._attrs

    def keys(self):
        return list(self._attrs.keys())

    def items(self):
        """Iterate (name, dmx_type, value)."""
        for k, (t, v) in self._attrs.items():
            yield k, t, v

    def remove(self, name):
        self._attrs.pop(name, None)

    def __repr__(self):
        return "<Element %s %r %s (%d attrs)>" % (self.type, self.name, self.id[:8], len(self._attrs))


def _referenced(el):
    """Child elements referenced by el, in attribute order."""
    out = []
    for _n, t, v in el.items():
        if t == "element":
            if v is not None:
                out.append(v)
        elif t == "element_array":
            out.extend(e for e in v if e is not None)
    return out


def collect_elements(root):
    """All elements reachable from root, pre-order DFS in attribute order (root first)."""
    order, seen = [], set()
    stack = [root]
    while stack:
        e = stack.pop()
        if id(e) in seen:
            continue
        seen.add(id(e))
        order.append(e)
        stack.extend(reversed(_referenced(e)))
    return order


def structure_equal(a, b, tol=0.0):
    """Deep structural comparison of two element graphs (ids included). Returns True/False."""
    ea, eb = collect_elements(a), collect_elements(b)
    if len(ea) != len(eb):
        return False
    for x, y in zip(ea, eb):
        if x.type != y.type or x.name != y.name or x.id != y.id or x.keys() != y.keys():
            return False
        for n in x.keys():
            tx, vx = x._attrs[n]
            ty, vy = y._attrs[n]
            if tx != ty:
                return False
            if tx == "element":
                if (vx is None) != (vy is None) or (vx is not None and vx.id != vy.id):
                    return False
            elif tx == "element_array":
                if [e.id if e is not None else None for e in vx] != [e.id if e is not None else None for e in vy]:
                    return False
            elif tol and tx.replace("_array", "") in ("float", "vector2", "vector3", "vector4", "qangle",
                                                       "quaternion", "matrix", "time"):
                if not _approx(vx, vy, tol):
                    return False
            elif vx != vy:
                return False
    return True


def _approx(a, b, tol):
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_approx(x, y, tol) for x, y in zip(a, b))
    return abs(a - b) <= tol


# --------------------------------------------------------------------------- header helpers
def _parse_header(data):
    m = _HEADER_RE.match(data[:512].lstrip())
    if not m:
        raise DmxError("not a DMX file (header missing)")
    off = len(data[:512]) - len(data[:512].lstrip())
    return (m.group(1).decode(), int(m.group(2)), m.group(3).decode(), int(m.group(4)), off + m.end())


# --------------------------------------------------------------------------- public API
def load(path):
    """Read a .dmx file (binary or keyvalues2) and return the root Element.

    The header is available as ``root.header`` -- not stored on the slotted Element, use
    :func:`load_with_header` when you need it."""
    return load_with_header(path)[0]


def load_with_header(path):
    with open(path, "rb") as fh:
        data = fh.read()
    return loads(data)


def loads(data):
    """Parse DMX bytes -> (root Element, (encoding, enc_version, format, format_version))."""
    enc, ver, fmt, fver, hend = _parse_header(data)
    if enc == "binary":
        return _BinaryReader(data, hend, ver).read(), (enc, ver, fmt, fver)
    if enc in ("keyvalues2", "keyvalues2_flat"):
        text = data[hend:].decode("utf-8", errors="replace")
        return _parse_kv2(text), (enc, ver, fmt, fver)
    raise DmxError("unsupported DMX encoding %r %d" % (enc, ver))


def loads_kv2(text):
    return _parse_kv2(text)


def save(root, path, encoding="binary", format_name="model", format_version=22, encoding_version=None):
    """Write ``root`` to ``path``.  encoding: "binary" (v9 default) or "keyvalues2" (v1 default)."""
    if encoding == "binary":
        blob = _write_binary(root, encoding_version or 9, format_name, format_version)
    elif encoding in ("keyvalues2", "kv2", "text"):
        blob = dumps_kv2(root, format_name, format_version, encoding_version or 1).encode("utf-8")
    else:
        raise DmxError("unknown encoding %r" % (encoding,))
    with open(path, "wb") as fh:
        fh.write(blob)


# =========================================================================== BINARY READER
def _group(flat, n):
    it = iter(flat)
    return list(zip(*([it] * n)))


class _BinaryReader(object):
    def __init__(self, data, pos, ver):
        self.d = data
        self.p = pos
        self.ver = ver
        self.strings = []

    # primitives
    def i32(self):
        v = struct.unpack_from("<i", self.d, self.p)[0]
        self.p += 4
        return v

    def cstr(self):
        d = self.d
        e = d.index(b"\x00", self.p)
        s = d[self.p:e].decode("utf-8", errors="replace")
        self.p = e + 1
        return s

    def dict_str(self):
        """String reference as used for element type/name and attribute names."""
        if self.ver < 2:
            return self.cstr()
        if self.ver >= 5:
            idx = self.i32()
        else:
            idx = struct.unpack_from("<h", self.d, self.p)[0]
            self.p += 2
        return "" if idx < 0 else self.strings[idx]

    def read(self):
        d = self.d
        ver = self.ver
        self.p = d.index(b"\x00", self.p) + 1  # skip rest of header line + its NUL terminator
        if ver >= 9:
            nprefix = self.i32()
            if nprefix:
                raise DmxError("binary 9 prefix elements are not supported")
        if ver >= 2:
            if ver >= 5:
                n = self.i32()
            else:
                n = struct.unpack_from("<h", d, self.p)[0]
                self.p += 2
            for _ in range(n):
                self.strings.append(self.cstr())
        nel = self.i32()
        elems = []
        for _ in range(nel):
            t = self.dict_str()
            name = self.dict_str() if ver >= 4 else self.cstr()
            guid = uuid.UUID(bytes_le=bytes(d[self.p:self.p + 16]))
            self.p += 16
            elems.append(Element(t, name, guid))
        arr_off = _ARRAY_OFFSET_V9 if ver >= 9 else _ARRAY_OFFSET_OLD
        for el in elems:
            nattr = self.i32()
            for _ in range(nattr):
                aname = self.dict_str()
                tid = d[self.p]
                self.p += 1
                if tid > arr_off:
                    base, is_arr = tid - arr_off, True
                else:
                    base, is_arr = tid, False
                if ver == 1 and base == 7:
                    raise DmxError("object-id attributes (v1) unsupported")
                if base < 1 or base >= len(TYPE_NAMES):
                    raise DmxError("unknown attribute type id %d (attr %r)" % (tid, aname))
                tname = TYPE_NAMES[base]
                if is_arr:
                    val = self._array(base, elems)
                    tname += "_array"
                else:
                    val = self._scalar(base, elems)
                el._attrs[aname] = (tname, val)
        return elems[0] if elems else Element()

    # values
    def _elem_ref(self, elems):
        idx = self.i32()
        if idx == -1:
            return None
        if idx == -2:       # external reference by guid string
            self.cstr()
            return None
        return elems[idx]

    def _scalar(self, base, elems):
        d = self.d
        p = self.p
        if base == 1:
            return self._elem_ref(elems)
        if base == 2:
            self.p += 4
            return struct.unpack_from("<i", d, p)[0]
        if base == 3:
            self.p += 4
            return struct.unpack_from("<f", d, p)[0]
        if base == 4:
            self.p += 1
            return d[p] != 0
        if base == 5:
            if self.ver >= 5:
                idx = self.i32()
                return "" if idx < 0 else self.strings[idx]
            return self.cstr()
        if base == 6:
            n = self.i32()
            v = bytes(d[self.p:self.p + n])
            self.p += n
            return v
        if base == 7:
            self.p += 4
            return struct.unpack_from("<i", d, p)[0] / 10000.0
        if base == 8:
            self.p += 4
            return tuple(d[p:p + 4])
        if base in (9, 10, 11, 12, 13):
            n = {9: 2, 10: 3, 11: 4, 12: 3, 13: 4}[base]
            self.p += 4 * n
            return struct.unpack_from("<%df" % n, d, p)
        if base == 14:
            self.p += 64
            return struct.unpack_from("<16f", d, p)
        if base == 15:
            self.p += 8
            return struct.unpack_from("<Q", d, p)[0]
        if base == 16:
            self.p += 1
            return d[p]
        raise DmxError("bad type %d" % base)

    def _array(self, base, elems):
        d = self.d
        n = self.i32()
        p = self.p
        if base == 1:
            self.p += 4 * n
            refs = struct.unpack_from("<%di" % n, d, p)
            return [elems[i] if i >= 0 else None for i in refs]
        if base == 2:
            self.p += 4 * n
            return list(struct.unpack_from("<%di" % n, d, p))
        if base == 3:
            self.p += 4 * n
            return list(struct.unpack_from("<%df" % n, d, p))
        if base == 4:
            self.p += n
            return [b != 0 for b in d[p:p + n]]
        if base == 5:
            return [self.cstr() for _ in range(n)]
        if base == 6:
            out = []
            for _ in range(n):
                ln = self.i32()
                out.append(bytes(d[self.p:self.p + ln]))
                self.p += ln
            return out
        if base == 7:
            self.p += 4 * n
            return [x / 10000.0 for x in struct.unpack_from("<%di" % n, d, p)]
        if base == 8:
            self.p += 4 * n
            return _group(d[p:p + 4 * n], 4)
        if base in (9, 10, 11, 12, 13):
            k = {9: 2, 10: 3, 11: 4, 12: 3, 13: 4}[base]
            self.p += 4 * k * n
            return _group(struct.unpack_from("<%df" % (k * n), d, p), k)
        if base == 14:
            self.p += 64 * n
            return _group(struct.unpack_from("<%df" % (16 * n), d, p), 16)
        if base == 15:
            self.p += 8 * n
            return list(struct.unpack_from("<%dQ" % n, d, p))
        if base == 16:
            self.p += n
            return list(d[p:p + n])
        raise DmxError("bad array type %d" % base)


# =========================================================================== BINARY WRITER
def _write_binary(root, ver, format_name, format_version):
    if ver < 5:
        raise DmxError("binary writer only supports encoding >= 5 (default 9)")
    elems = collect_elements(root)
    index = {id(e): i for i, e in enumerate(elems)}
    strings, sidx = [], {}

    def S(s):
        i = sidx.get(s)
        if i is None:
            i = sidx[s] = len(strings)
            strings.append(s)
        return i

    arr_off = _ARRAY_OFFSET_V9 if ver >= 9 else _ARRAY_OFFSET_OLD
    pk = struct.pack
    body = []
    ap = body.append

    # element headers
    head = [pk("<i", len(elems))]
    for e in elems:
        head.append(pk("<ii", S(e.type), S(e.name)))
        head.append(uuid.UUID(e.id).bytes_le)
    # attributes
    for e in elems:
        ap(pk("<i", len(e._attrs)))
        for name, (t, v) in e._attrs.items():
            is_arr = t.endswith("_array")
            base_name = t[:-6] if is_arr else t
            tid = _TYPE_ID[base_name] + (arr_off if is_arr else 0)
            ap(pk("<iB", S(name), tid))
            if is_arr:
                ap(_pack_array(base_name, v, index, S))
            else:
                ap(_pack_scalar(base_name, v, index, S))

    out = [("<!-- dmx encoding binary %d format %s %d -->\n" % (ver, format_name, format_version)).encode("ascii"),
           b"\x00"]
    if ver >= 9:
        out.append(pk("<i", 0))
    out.append(pk("<i", len(strings)))
    out.extend(s.encode("utf-8") + b"\x00" for s in strings)
    out.extend(head)
    out.extend(body)
    return b"".join(out)


def _pack_scalar(t, v, index, S):
    pk = struct.pack
    if t == "element":
        return pk("<i", -1 if v is None else index[id(v)])
    if t == "int":
        return pk("<i", v)
    if t == "float":
        return pk("<f", v)
    if t == "bool":
        return b"\x01" if v else b"\x00"
    if t == "string":
        return pk("<i", S(v))
    if t == "binary":
        return pk("<i", len(v)) + bytes(v)
    if t == "time":
        return pk("<i", int(round(v * 10000.0)))
    if t == "color":
        return bytes(v)
    if t in ("vector2", "vector3", "vector4", "qangle", "quaternion", "matrix"):
        return pk("<%df" % len(v), *v)
    if t == "uint64":
        return pk("<Q", v)
    if t == "uint8":
        return bytes((v,))
    raise DmxError("cannot write type %r" % t)


def _pack_array(t, v, index, S):
    pk = struct.pack
    n = len(v)
    hdr = pk("<i", n)
    if t == "element":
        return hdr + pk("<%di" % n, *[-1 if e is None else index[id(e)] for e in v])
    if t == "int":
        return hdr + pk("<%di" % n, *v)
    if t == "float":
        return hdr + pk("<%df" % n, *v)
    if t == "bool":
        return hdr + bytes(1 if b else 0 for b in v)
    if t == "string":
        return hdr + b"".join(s.encode("utf-8") + b"\x00" for s in v)
    if t == "binary":
        return hdr + b"".join(pk("<i", len(b)) + bytes(b) for b in v)
    if t == "time":
        return hdr + pk("<%di" % n, *[int(round(x * 10000.0)) for x in v])
    if t == "color":
        return hdr + b"".join(bytes(c) for c in v)
    if t in ("vector2", "vector3", "vector4", "qangle", "quaternion", "matrix"):
        flat = list(chain.from_iterable(v))
        return hdr + pk("<%df" % len(flat), *flat)
    if t == "uint64":
        return hdr + pk("<%dQ" % n, *v)
    if t == "uint8":
        return hdr + bytes(v)
    raise DmxError("cannot write array of %r" % t)


# =========================================================================== KEYVALUES2
_TOKEN_RE = re.compile(r'"((?:[^"\\]|\\.)*)"|([{}\[\],])|//[^\n]*|[^\s"{}\[\],]+')
_ESC_RE = re.compile(r"\\(.)")
_ESC_MAP = {"n": "\n", "t": "\t", "\\": "\\", '"': '"'}


def _unesc(s):
    if "\\" not in s:
        return s
    return _ESC_RE.sub(lambda m: _ESC_MAP.get(m.group(1), "\\" + m.group(1)), s)


def _esc(s):
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fnum(x):
    return "%.9g" % x


def _kv_scalar(t, s):
    if t == "int" or t == "uint64" or t == "uint8":
        return int(s)
    if t == "float":
        return float(s)
    if t == "bool":
        return s.strip() not in ("0", "false", "False", "")
    if t == "string":
        return s
    if t == "time":
        return float(s)
    if t == "color":
        return tuple(int(float(x)) for x in s.split())
    if t in ("vector2", "vector3", "vector4", "qangle", "quaternion", "matrix"):
        return tuple(float(x) for x in s.split())
    if t == "binary":
        return bytes.fromhex(s.replace(" ", "").replace("\n", ""))
    raise DmxError("bad kv2 type %r" % t)


def _parse_kv2(text):
    toks = []
    for m in _TOKEN_RE.finditer(text):
        g = m.group(1)
        if g is not None:
            toks.append(("s", _unesc(g) if "\\" in g else g))
        elif m.group(2):
            toks.append((m.group(2), m.group(2)))
    n = len(toks)
    registry = {}

    def get_el(eid):
        e = registry.get(eid)
        if e is None:
            e = registry[eid] = Element("", "", eid)
        return e

    pos = [0]
    order = []

    def parse_body(tname):
        # expects '{' at toks[pos]
        if toks[pos[0]][0] != "{":
            raise DmxError("kv2: expected '{' after %r" % tname)
        pos[0] += 1
        attrs = []
        eid = None
        name = ""
        while True:
            kind, val = toks[pos[0]]
            if kind == "}":
                pos[0] += 1
                break
            if kind != "s":
                raise DmxError("kv2: unexpected token %r" % (val,))
            key = val
            t = toks[pos[0] + 1][1]
            pos[0] += 2
            if t == "elementid":
                eid = toks[pos[0]][1]
                pos[0] += 1
            elif t == "element":
                ref = toks[pos[0]][1]
                pos[0] += 1
                attrs.append((key, "element", get_el(ref) if ref else None))
            elif t == "element_array":
                pos[0] += 1  # '['
                lst = []
                while toks[pos[0]][0] != "]":
                    k2, v2 = toks[pos[0]]
                    if k2 == ",":
                        pos[0] += 1
                        continue
                    if toks[pos[0] + 1][0] == "{":
                        pos[0] += 1
                        lst.append(parse_body(v2))
                    else:  # "element" "id"
                        ref = toks[pos[0] + 1][1]
                        pos[0] += 2
                        lst.append(get_el(ref) if ref else None)
                pos[0] += 1
                attrs.append((key, "element_array", lst))
            elif toks[pos[0]][0] == "{":
                attrs.append((key, "element", parse_body(t)))   # inline element attribute
            elif t.endswith("_array"):
                base = t[:-6]
                pos[0] += 1
                lst = []
                while toks[pos[0]][0] != "]":
                    k2, v2 = toks[pos[0]]
                    pos[0] += 1
                    if k2 == ",":
                        continue
                    lst.append(_kv_scalar(base, v2))
                pos[0] += 1
                attrs.append((key, t, lst))
            else:
                sval = toks[pos[0]][1]
                pos[0] += 1
                if key == "name" and t == "string":
                    name = sval
                else:
                    attrs.append((key, t, _kv_scalar(t, sval)))
        el = get_el(eid) if eid else Element(tname, name)
        el.type = tname
        el.name = name
        for k, t, v in attrs:
            el._attrs[k] = (t, v)
        order.append(el)
        return el

    first = None
    while pos[0] < n:
        kind, val = toks[pos[0]]
        if kind != "s":
            raise DmxError("kv2: unexpected token %r" % (val,))
        pos[0] += 1
        el = parse_body(val)
        if first is None:
            first = el
    if first is None:
        raise DmxError("kv2: empty file")
    return first


def dumps_kv2(root, format_name="model", format_version=22, encoding_version=1):
    elems = collect_elements(root)
    out = ["<!-- dmx encoding keyvalues2 %d format %s %d -->\n" % (encoding_version, format_name, format_version)]
    for e in elems:
        L = ['"%s"' % _esc(e.type), "{", '\t"id" "elementid" "%s"' % e.id,
             '\t"name" "string" "%s"' % _esc(e.name)]
        for name, t, v in e.items():
            qn = _esc(name)
            if t == "element":
                L.append('\t"%s" "element" "%s"' % (qn, v.id if v is not None else ""))
            elif t == "element_array":
                if v:
                    L.append('\t"%s" "element_array"' % qn)
                    L.append("\t[")
                    L.append(",\n".join('\t\t"element" "%s"' % (x.id if x is not None else "") for x in v))
                    L.append("\t]")
                else:
                    L.append('\t"%s" "element_array" [ ]' % qn)
            elif t.endswith("_array"):
                if v:
                    base = t[:-6]
                    L.append('\t"%s" "%s"' % (qn, t))
                    L.append("\t[")
                    L.append(",\n".join('\t\t"%s"' % _kv_fmt(base, x) for x in v))
                    L.append("\t]")
                else:
                    L.append('\t"%s" "%s" [ ]' % (qn, t))
            else:
                L.append('\t"%s" "%s" "%s"' % (qn, t, _kv_fmt(t, v)))
        L.append("}\n")
        out.append("\n".join(L))
    return "\n".join(out)


def _kv_fmt(t, v):
    if t == "string":
        return _esc(v)
    if t == "bool":
        return "1" if v else "0"
    if t in ("int", "uint64", "uint8"):
        return str(int(v))
    if t in ("float", "time"):
        return _fnum(v)
    if t == "color":
        return " ".join(str(int(c)) for c in v)
    if t == "binary":
        return bytes(v).hex()
    return " ".join(_fnum(x) for x in v)
