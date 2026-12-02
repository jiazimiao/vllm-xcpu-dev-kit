"""合并当前目录的 .vscode/settings.json，配置 Git 仓库探测。"""

import argparse
import json
import os
import re
from pathlib import Path


def read_settings(text):
    json_string = r'"(?:\\.|[^"\\])*"'
    # Mask JSONC syntax with spaces so the parser's offsets still refer to the file.
    json_text = re.sub(
        json_string + r"|//[^\r\n]*|/\*[\s\S]*?\*/",
        lambda match: (
            match[0] if match[0].startswith('"') else re.sub(r"[^\r\n]", " ", match[0])
        ),
        text,
    )
    json_text = re.sub(
        json_string + r"|,(?=\s*[}\]])",
        lambda match: " " if match[0] == "," else match[0],
        json_text,
    )
    if not json_text.strip():
        return {}, json_text
    settings = json.loads(json_text)
    if not isinstance(settings, dict):
        raise TypeError("设置文件应包含一个 JSONC 对象。")
    return settings, json_text


def merge_settings(text, repositories, newline):
    scan_repos = "git.scanRepositories"
    auto_repository_detection = "git.autoRepositoryDetection"
    settings, json_text = read_settings(text)
    existing = settings.get(scan_repos, [])
    if not isinstance(existing, list) or any(
        not isinstance(path, str) for path in existing
    ):
        raise TypeError(f"{scan_repos} 应为路径数组。")

    updates = {}
    known_paths = {os.path.normpath(path) for path in existing}
    missing = [
        path for path in repositories if os.path.normpath(path) not in known_paths
    ]
    if missing:
        updates[scan_repos] = missing
    auto_detect = settings.get(auto_repository_detection)
    if auto_detect is not True and auto_detect != "subFolders":
        updates[auto_repository_detection] = "subFolders"
    if not updates:
        return text

    if not json_text.strip():
        if text and not text.endswith(("\r", "\n")):
            text += newline
        new_settings = json.dumps(updates, ensure_ascii=False, indent=2)
        return text + new_settings.replace("\n", newline) + newline

    # Edit only the affected values and insert new keys at the opening brace.
    decoder = json.JSONDecoder()
    whitespace = re.compile(r"\s*")
    opening = whitespace.match(json_text).end()
    cursor = whitespace.match(json_text, opening + 1).end()
    spans = {}
    while json_text[cursor] != "}":
        key, key_end = decoder.raw_decode(json_text, cursor)
        colon = whitespace.match(json_text, key_end).end()
        value_start = whitespace.match(json_text, colon + 1).end()
        _, value_end = decoder.raw_decode(json_text, value_start)
        spans[key] = value_start, value_end
        cursor = whitespace.match(json_text, value_end).end()
        if json_text[cursor] == ",":
            cursor = whitespace.match(json_text, cursor + 1).end()

    edits = []
    for key in (scan_repos, auto_repository_detection):
        if key not in updates or key not in spans:
            continue
        value = updates.pop(key)
        start, end = spans[key]
        if key == scan_repos:
            items = ", ".join(json.dumps(path, ensure_ascii=False) for path in value)
            separator = ", " if existing else ""
            edits.append((start + 1, start + 1, items + separator))
        else:
            edits.append((start, end, json.dumps(value)))

    if updates:
        fields = [
            f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)}"
            for key, value in updates.items()
        ]
        insertion = newline + ("," + newline).join(fields)
        if settings:
            insertion += ","
        if not text[opening + 1 :].startswith(("\n", "\r")):
            insertion += newline
        edits.append((opening + 1, opening + 1, insertion))

    for start, end, replacement in sorted(edits, reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        add_help=False,
        epilog="为 dev kit 及其子仓库加入相对于当前目录的探测路径，保留已有设置和 JSONC 注释。",
    )
    parser.add_argument("-h", "--help", action="help", help="显示帮助并退出。")
    parser.parse_args()
    workspace = Path.cwd()
    dev_kit = Path(__file__).resolve().parents[1]
    settings_file = workspace / ".vscode/settings.json"
    repositories = [
        Path(os.path.relpath(path, workspace)).as_posix()
        for path in [dev_kit, *sorted(dev_kit.iterdir())]
        if (path / ".git").exists() and path != workspace
    ]

    try:
        with settings_file.open(encoding="utf-8", newline="") as stream:
            original = stream.read()
    except FileNotFoundError:
        original = "{}\n"

    bom = "\ufeff" if original.startswith("\ufeff") else ""
    newline = "\r\n" if "\r\n" in original else "\n"
    try:
        updated = bom + merge_settings(
            original.removeprefix(bom), repositories, newline
        )
    except (TypeError, ValueError) as error:
        parser.exit(1, f"{settings_file}: {error}\n")
    if updated != original or not settings_file.exists():
        settings_file.parent.mkdir(exist_ok=True)
        with settings_file.open("w", encoding="utf-8", newline="") as stream:
            stream.write(updated)
    print(settings_file)


if __name__ == "__main__":
    main()
