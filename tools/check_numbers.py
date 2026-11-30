"""Check the page's numbers against data/numbers.json.

    python3 tools/check_numbers.py                       # every data-n element shows its numbers.json value
    python3 tools/check_numbers.py --sync                # rewrite those elements from numbers.json, then check
    python3 tools/check_numbers.py --untagged            # list digits in the page text that carry no data-n

The page shows numbers inside elements marked data-n="key"; numbers.json gives each key its value and the paper's
figure or section. The check stops at the first mismatch.
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "index.html"
DATA = ROOT / "data" / "numbers.json"
TAGGED = re.compile(r'(<(span|b) data-n="([A-Za-z0-9_]+)">)([^<]*)(</\2>)')
EM_DASH = "\u2014"                                       # none anywhere on the site
TEXT_FILES = [".html", ".css", ".js", ".json", ".md", ".py", ".txt", ".svg", ".sh"]


def load():
    return json.loads(DATA.read_text())["numbers"]


def text_files():
    for p in sorted(ROOT.rglob("*")):
        if ".git" not in p.parts and p.is_file() and p.suffix in TEXT_FILES:
            yield p, p.read_text(errors="replace")


def check_page(nums, sync):
    src = PAGE.read_text()
    if sync:
        def put(m):
            key = m.group(3)
            assert key in nums, f"data-n={key} is not in numbers.json"
            return m.group(1) + html.escape(nums[key]["value"], quote=False) + m.group(5)
        new = TAGGED.sub(put, src)
        if new != src:
            PAGE.write_text(new)
            print("synced index.html from numbers.json")
        src = new
    used = set()
    n = 0
    for m in TAGGED.finditer(src):
        key, shown = m.group(3), html.unescape(m.group(4))
        assert key in nums, f"data-n={key} is not in numbers.json"
        assert shown == nums[key]["value"], f"data-n={key} shows {shown!r}, numbers.json has {nums[key]['value']!r}"
        used.add(key)
        n += 1
    stray = re.findall(r'data-n="([^"]+)"', src)
    assert len(stray) == n, "a data-n element holds markup or is not a span or b; keep it plain text"
    unused = sorted(set(nums) - used)
    print(f"page: {n} tagged numbers, {len(used)} keys, all match numbers.json")
    if unused:
        print("numbers.json keys not on the page:", ", ".join(unused))


def check_text():
    bad = [f"{p.relative_to(ROOT)}: em dash" for p, t in text_files() if EM_DASH in t]
    assert not bad, "\n".join(bad)
    print("text: no em dashes")


def untagged():
    src = PAGE.read_text()
    src = re.sub(r"<(script|style|pre)[^>]*>.*?</\1>", " ", src, flags=re.S)
    src = re.sub(r"<head>.*?</head>", " ", src, flags=re.S)
    src = TAGGED.sub(" ", src)
    src = re.sub(r'(alt|aria-label|content)="[^"]*"', " ", src)
    text = html.unescape(re.sub(r"<[^>]+>", " ", src))
    for m in re.finditer(r"[^.\n]*\d[^.\n]*", text):
        s = " ".join(m.group(0).split())
        if s:
            print("  ", s)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--sync", action="store_true")
    a.add_argument("--untagged", action="store_true")
    o = a.parse_args()
    nums = load()
    check_page(nums, o.sync)
    check_text()
    if o.untagged:
        untagged()


if __name__ == "__main__":
    sys.exit(main())
