"""Package-local frozen baseline configuration and migration integrity checks."""
from pathlib import Path
import hashlib,json,yaml
CONFIG_KEY='ArcFusionNet_Current_Baseline'

def load_config(path=None):
    root=Path(__file__).resolve().parent
    document=yaml.safe_load((Path(path) if path else root/"model.yaml").read_text(encoding="utf8"))
    cfg=document[CONFIG_KEY]
    manifest=json.loads((root/"source_manifest.json").read_text(encoding="utf8"))
    canonical=json.dumps(cfg,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    if hashlib.sha256(canonical.encode()).hexdigest()!=manifest["canonical_config_sha256"]:
        raise ValueError("Frozen model configuration differs from its source node")
    for item in manifest["files"]:
        p=root/item["path"]
        if hashlib.sha256(p.read_bytes()).hexdigest()!=item["sha256"]:
            raise ValueError("Migrated package integrity mismatch: "+item["path"])
    return cfg
