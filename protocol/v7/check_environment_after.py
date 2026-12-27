import hashlib
import json
import re
import sys
from pathlib import Path

raw = Path(sys.argv[1])
before_path = raw / "environment_before/env_now.sha256"
after_path = raw / "environment_after/env_now.sha256"
before_lines = before_path.read_text().splitlines(keepends=True)
after_lines = after_path.read_text().splitlines(keepends=True)


def path_of(line):
    return line.split("  ", 1)[1].rstrip("\n")


before = {path_of(line): line for line in before_lines}
after = {path_of(line): line for line in after_lines}
assert len(before) == len(before_lines) and len(after) == len(after_lines)
extra = sorted(set(after) - set(before))
missing = sorted(set(before) - set(after))
pattern = re.compile(r"(?P<dir>\./(?:[^/\n]+/)*)__pycache__/(?P<mod>[^/.\n]+)\.cpython-311(?:\.opt-[12])?\.pyc")
bad = []
for path in extra:
    match = pattern.fullmatch(path)
    if match is None or match.group("dir") + match.group("mod") + ".py" not in before:
        bad.append(path)
kept = [line for line in after_lines if path_of(line) not in set(extra)]
result = {
    "baseline_files": len(before_lines),
    "after_files": len(after_lines),
    "extra_files": len(extra),
    "missing_files": missing,
    "non_bytecode_or_new_source_extras": bad,
    "remaining_listing_matches_baseline": kept == before_lines,
    "after_listing_sha256": hashlib.sha256(after_path.read_bytes()).hexdigest(),
    "remaining_listing_sha256": hashlib.sha256("".join(kept).encode()).hexdigest(),
}
result["passed"] = not missing and not bad and kept == before_lines
(raw / "environment_after/extra_files.txt").write_text("".join(path + "\n" for path in extra))
(raw / "environment_after/result.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
raise SystemExit(0 if result["passed"] else 2)
