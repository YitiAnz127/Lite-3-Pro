"""Load the release's controller variant and settings from its ONNX sidecar."""
import json
from pathlib import Path
from .policy import Controller, DEFAULT_MODEL

def load_policy(path=None, mode="learned"):
    path=Path(path or DEFAULT_MODEL)
    sidecar=path.with_suffix(".controller.json")
    config=json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
    variant=config.get("variant","original")
    if variant=="finish":
        from .finish_control import Controller as FinishController
        return FinishController(path, mode=mode, stability=float(config.get("stability", 1.0)))
    if variant == "finish":
        if mode != "learned":
            return Controller(path, mode=mode)
        from .finish_control import Controller as FinishController
        return FinishController(path, mode=mode, stability=float(config.get("stability", 1.0)))
    if variant=="recovery":
        from .recovery_control import Controller as Recovery
        return Recovery(path,mode=mode,stability=float(config.get("stability",1.)))
    if variant=="stable":
        from .stable_control import StableController
        return StableController(path,mode=mode,stability=float(config.get("stability",1.)))
    if variant=="original":
        return Controller(path,mode=mode)
    raise ValueError(f"Unknown controller variant {variant!r}")

