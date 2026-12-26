"""Claude readers for one inning column.

Two questions are asked per column, with the prompts measured in
experiments/claude_facts_2026-10 (facts) and experiments/claude_vision_2026-10
(corners). The request layouts are kept the same as in those runs so the
measured accuracy carries over.

- facts   : per cell, was there a plate appearance, how did it end, which out numeral
- corners : per cell, the marks at the 2B / 3B / home corners of the diamond
"""
import base64
import glob
import json
import os
import re
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
# --- What is sent to the model: change it here only (model upgrade or retirement). ---
# Checked without any API call by scorebook/test_read.py.
MODEL = os.environ.get("SB_MODEL", "claude-opus-5-5")
MAX_TOKENS = 16000
THINKING = {"type": "adaptive"}  # budget_tokens / "enabled" are rejected (400) by Opus 5.5 and later
EFFORT = os.environ.get("SB_EFFORT")  # low|medium|high|xhigh|max; unset = the model's default (medium on Opus 5.5)
API_URL = "https://api.anthropic.com/v1/messages"


def request_body(messages, system=None):
    """Every request goes through here: model, max_tokens, thinking, effort, then the content.
    No tools / tool_choice and no output_config.format: the replies are plain text with JSON in it."""
    body = {"model": MODEL, "max_tokens": MAX_TOKENS, "thinking": dict(THINKING)}
    if system is not None:
        body["system"] = system
    body["messages"] = messages
    if EFFORT:
        body["output_config"] = {"effort": EFFORT}
    return body


def sent_record():
    """What is stored next to each reply as "_sent"."""
    return {"model": MODEL, "thinking": THINKING["type"], "effort": EFFORT or "default"}


def _image(png):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                        "data": base64.b64encode(png).decode()}}

FACTS_PROMPT = open(os.path.join(HERE, "prompts", "facts.txt"), encoding="utf-8").read()
CORNERS_PROMPT = open(os.path.join(HERE, "prompts", "corners.txt"), encoding="utf-8").read()
FACTS_V2_PROMPT = open(os.path.join(HERE, "prompts", "facts_v2.txt"), encoding="utf-8").read()
# the second read: facts_v2 plus "unsure" per cell (experiments/flag_2026-11-23, adopted 2026-11-23)
FACTS_V2_UNSURE_PROMPT = open(os.path.join(HERE, "prompts", "facts_v2_unsure.txt"), encoding="utf-8").read()
HEADER_PROMPT = open(os.path.join(HERE, "prompts", "header.txt"), encoding="utf-8").read()
LINEUP_PROMPT = open(os.path.join(HERE, "prompts", "lineup.txt"), encoding="utf-8").read()

KINDS = ("facts", "facts_v2", "facts_v2_unsure", "corners", "header", "lineup")


def facts_request(png, nrows, prompt=FACTS_PROMPT):
    return request_body(
        [{"role": "user", "content": [
            _image(png),
            {"type": "text", "text": "This column has N = %d batter rows (r1 .. r%d)." % (nrows, nrows)},
        ]}],
        system=[{"type": "text", "text": prompt.replace("{nrows}", "N"),
                 "cache_control": {"type": "ephemeral"}}],
    )


def facts_v2_request(png, nrows):
    """facts plus strikeout / scored / left_on_base (2026-10-21); same layout as facts."""
    return facts_request(png, nrows, FACTS_V2_PROMPT)


def facts_v2_unsure_request(png, nrows):
    """facts_v2 plus an "unsure" list per cell: the tool's second read (experiments/flag_2026-11-23)."""
    return facts_request(png, nrows, FACTS_V2_UNSURE_PROMPT)


def header_request(png, nrows=0):
    """The line-score box at the top of the sheet (one call per sheet, 2026-10-21)."""
    return request_body([{"role": "user", "content": [
        _image(png),
        {"type": "text", "text": HEADER_PROMPT},
    ]}])


def lineup_request(png, nrows=0):
    """The lineup columns (names, jersey numbers, substitutes): one call per sheet (2026-10-22)."""
    return request_body([{"role": "user", "content": [
        _image(png),
        {"type": "text", "text": LINEUP_PROMPT},
    ]}])


REQUESTS = {"facts": facts_request, "facts_v2": facts_v2_request, "facts_v2_unsure": facts_v2_unsure_request, "header": header_request, "lineup": lineup_request}


def corners_request(png, nrows):
    return request_body([{"role": "user", "content": [
        _image(png),
        {"type": "text", "text": CORNERS_PROMPT.replace("{nrows}", str(nrows))},
    ]}])


def reply_json(resp):
    """The JSON object in the last text block of an API response; None if unusable."""
    texts = [b.get("text", "") for b in resp.get("content", []) if b.get("type") == "text"]
    if not texts:
        return None
    text = texts[-1].strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return obj if isinstance(obj, dict) else None


def parse_reply(resp):
    """Pull the {"cells": ...} object out of an API response; None if unusable."""
    obj = reply_json(resp)
    cells = obj.get("cells") if obj else None
    return cells if isinstance(cells, dict) else None


def parse_header(resp):
    """[{"innings": [...], "total": n}, ...] from a header reply; None if unusable."""
    obj = reply_json(resp)
    rows = obj.get("rows") if obj else None
    return rows if isinstance(rows, list) else None


def parse_lineup(resp):
    """[{"slot": n, "players": [{"name", "jersey", "from_inning"}, ...]}, ...]; None if unusable."""
    obj = reply_json(resp)
    slots = obj.get("slots") if obj else None
    return slots if isinstance(slots, list) else None


PARSERS = {"header": parse_header, "lineup": parse_lineup}


class ReplayReader:
    """Serve replies stored as <dir>/<sheet>_c<col>.json (raw API responses)."""

    def __init__(self, facts_dir, corners_dir, **more):
        self.dirs = {"facts": facts_dir, "corners": corners_dir, **more}
        self.missing = []

    def read(self, kind, sheet, column):
        path = os.path.join(self.dirs[kind], f"{sheet}_c{column.index}.json")
        if not os.path.exists(path):
            self.missing.append(path)
            return None
        return stored_cells(path, kind)


def stored_cells(path, kind):
    """What a saved raw API response says; None if unusable."""
    with open(path, encoding="utf-8") as f:
        return PARSERS.get(kind, parse_reply)(json.load(f))


def fully_read(cache_dir, sheet, columns, kinds=("facts_v2", "corners")):
    """True if every one of these columns has a saved reply of each kind and none of the sheet's
    saved replies is unusable, i.e. reading it again calls the API for nothing. An earlier reading
    that stopped halfway (API error) leaves some columns without a reply."""
    if not all(os.path.exists(os.path.join(cache_dir, kind, f"{sheet}_c{i}.json"))
               for kind in kinds for i in columns):
        return False
    return all(stored_cells(p, kind) is not None for kind in KINDS
               for p in glob.glob(os.path.join(cache_dir, kind, glob.escape(sheet) + "_c*.json")))


class ApiReader:
    """Call the Anthropic API. Every raw response is saved under cache_dir,
    so a rerun replays from disk instead of paying again.

    A reply that holds no usable JSON is replayed as unusable too, so that an evaluation run
    stays as it was measured. With reread_unusable=True (the web page) it is set aside as
    <name>.unusable<N> and the crop is read again."""

    def __init__(self, cache_dir, api_key=None, reread_unusable=False):
        # cloud sessions do not pass ANTHROPIC_API_KEY through, so SCOREBOOK_API_KEY is read first
        self.key = api_key or os.environ.get("SCOREBOOK_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("SCOREBOOK_API_KEY / ANTHROPIC_API_KEY is not set (use --replay to run from stored replies)")
        self.cache_dir = cache_dir
        self.reread_unusable = reread_unusable
        for kind in KINDS:
            os.makedirs(os.path.join(cache_dir, kind), exist_ok=True)
        self.usage = []

    def read(self, kind, sheet, column):
        path = os.path.join(self.cache_dir, kind, f"{sheet}_c{column.index}.json")
        if os.path.exists(path):
            cells = stored_cells(path, kind)
            if cells is not None or not self.reread_unusable:
                return cells
            n = 1
            while os.path.exists(f"{path}.unusable{n}"):
                n += 1
            os.replace(path, f"{path}.unusable{n}")
        build = REQUESTS.get(kind, corners_request)
        body = build(column.png, column.nrows)
        resp = self._post(body)
        resp["_sent"] = sent_record()
        with open(path, "w", encoding="utf-8") as f:
            json.dump(resp, f, ensure_ascii=False)
        self.usage.append(resp.get("usage", {}))
        return PARSERS.get(kind, parse_reply)(resp)

    def _post(self, body):
        data = json.dumps(body).encode()
        for attempt in range(5):
            req = urllib.request.Request(API_URL, data=data, headers={
                "x-api-key": self.key, "anthropic-version": "2023-06-01",
                "content-type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")[:500]
                if e.code in (400, 401, 403, 404) or attempt == 4:
                    raise RuntimeError(f"API error {e.code}: {msg}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == 4:
                    raise
            time.sleep(15 * (attempt + 1))
