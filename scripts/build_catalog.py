#!/usr/bin/env python3
"""从 README.md 的目录表和各篇文章开头生成 docs/site/catalog.json，
并把 app.js 和 style.css 的版本号写进 docs/index.html，让读者拿到新版而不是浏览器缓存。

新增、改名或移动文章，或改动 app.js、style.css 后运行：
    python3 scripts/build_catalog.py
只检查是否需要更新：
    python3 scripts/build_catalog.py --check
"""
import hashlib
import json
import posixpath
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "site" / "catalog.json"
PAGE = DOCS / "index.html"
LINK = re.compile(r"\[([^\]]+)\]\(([^)\s#]+\.md)(?:#[^)]*)?\)")


def section(text, heading):
    """返回指定二级标题下的内容，没有则返回空串。"""
    match = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", text, re.M | re.S)
    return match.group(1) if match else ""


def doc_id(path):
    """docs/algorithms/x/y.md -> algorithms/x/y"""
    return path.removeprefix("docs/").removesuffix(".md")


def read_article(item_id, summary):
    text = (DOCS / f"{item_id}.md").read_text(encoding="utf-8")
    title = re.search(r"^# (.+)$", text, re.M)
    time = re.search(r"^- 时间：(.+)$", text, re.M)
    year = re.search(r"(?:19|20)\d\d", time.group(1)) if time else None
    if not title or not year:
        raise SystemExit(f"{item_id}.md 缺少一级标题，或“- 时间：”一行里没有年份")
    related = []
    for _, href in LINK.findall(section(text, "在谱系中的位置")):
        if "://" in href:
            continue
        target = posixpath.normpath(posixpath.join(posixpath.dirname(item_id), href))
        target = target.removesuffix(".md")
        if target.startswith("algorithms/") and target != item_id and target not in related:
            related.append(target)
    name = title.group(1).strip()
    return {
        "id": item_id,
        "title": name,
        "short": name.split("：")[0],
        "summary": summary,
        "time": time.group(1).strip(),
        "year": int(year.group()),
        "related": related,
    }


def build():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    families = []
    for block in re.split(r"^### ", section(readme, "目录与进度"), flags=re.M)[1:]:
        name, _, body = block.partition("\n")
        items = []
        for line in body.splitlines():
            link = LINK.search(line) if line.startswith("|") else None
            if link:
                summary = line.strip().strip("|").split("|")[-1].strip()
                items.append(read_article(doc_id(link.group(2)), summary))
        if items:
            families.append({"id": posixpath.dirname(items[0]["id"]), "name": name.strip(), "items": items})

    listed = [item["id"] for family in families for item in family["items"]]
    on_disk = {
        path.relative_to(DOCS).with_suffix("").as_posix()
        for path in (DOCS / "algorithms").glob("*/*.md")
        if path.name != "README.md"
    }
    if missing := sorted(on_disk - set(listed)):
        raise SystemExit("这些文章还没有列进 README.md 的目录表：\n  " + "\n  ".join(missing))
    for family in families:
        for item in family["items"]:
            item["related"] = [target for target in item["related"] if target in on_disk]

    routes = []
    for line in re.findall(r"^\d+\. (.+)$", section(readme, "怎么学"), re.M):
        steps = [doc_id(href) for _, href in LINK.findall(line)]
        if steps:
            routes.append({"goal": line.rsplit("：", 1)[-1].strip().rstrip("。"), "steps": steps})
    return {"families": families, "routes": routes}


def stamp():
    """返回写好版本号的 index.html。"""
    digest = hashlib.sha256()
    for name in ("app.js", "style.css"):
        digest.update((DOCS / "site" / name).read_bytes())
    return re.sub(r"(site/(?:app\.js|style\.css)\?v=)\w+", rf"\g<1>{digest.hexdigest()[:10]}",
                  PAGE.read_text(encoding="utf-8"))


def main():
    data = build()
    outputs = {OUT: json.dumps(data, ensure_ascii=False, indent=1) + "\n", PAGE: stamp()}
    stale = [path for path, text in outputs.items()
             if not path.exists() or path.read_text(encoding="utf-8") != text]
    names = "、".join(path.relative_to(ROOT).as_posix() for path in stale)
    if "--check" in sys.argv[1:]:
        if stale:
            raise SystemExit(f"{names} 已过期，请运行 python3 scripts/build_catalog.py")
        print("目录和版本号都是最新的")
        return
    for path in stale:
        path.write_text(outputs[path], encoding="utf-8")
    print(f"{'已更新 ' + names if stale else '没有变化'}：{len(data['families'])} 个家族，"
          f"{sum(len(f['items']) for f in data['families'])} 篇，{len(data['routes'])} 条路线")


if __name__ == "__main__":
    main()
