"""Minimal GDC API helpers (standard library only), with retries."""
import json, time, urllib.request, urllib.error

API = "https://api.gdc.cancer.gov"

def _req(url, payload=None, tries=6, timeout=300):
    data = None if payload is None else json.dumps(payload).encode()
    hdr = {"Content-Type": "application/json"} if data else {}
    last = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=hdr), timeout=timeout) as r:
                return r.read()
        except Exception as e:  # network hiccup, 5xx, timeout
            last = e
            time.sleep(min(60, 5 * 2 ** k))
    raise RuntimeError(f"GDC request failed after {tries} tries: {url} ({last})")

def post(endpoint, payload):
    return json.loads(_req(f"{API}/{endpoint}", payload))["data"]

def flt(*conds):
    return {"op": "and", "content": [
        {"op": "in", "content": {"field": f, "value": list(v)}} for f, v in conds]}

def facets(endpoint, filters, fields):
    return post(endpoint, {"filters": filters, "facets": ",".join(fields), "size": 0})["aggregations"]

def hits(endpoint, filters, fields, page=500):
    out, frm = [], 0
    while True:
        h = post(endpoint, {"filters": filters, "fields": ",".join(fields),
                            "size": page, "from": frm})["hits"]
        out += h
        if len(h) < page:
            return out
        frm += page

def download(file_id, dest, tries=6):
    import os
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    with open(tmp, "wb") as f:
        f.write(_req(f"{API}/data/{file_id}", tries=tries, timeout=600))
    os.replace(tmp, dest)
    return dest
