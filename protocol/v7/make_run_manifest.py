import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = {}
for path in sorted(root.rglob("*")):
    if path.is_file() and path.name != "run_manifest.json":
        files[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
manifest = {"schema": "evidence-from-labels/llama-confirm-run-manifest-v1", "files": files}
(root / "run_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
print(
    json.dumps(
        {
            "files": len(files),
            "run_manifest_sha256": hashlib.sha256((root / "run_manifest.json").read_bytes()).hexdigest(),
        },
        indent=2,
    )
)
