"""Fixed-scene calibrated controller, combining depth/IMU stability and pedestrian clearance."""
import json
from pathlib import Path
from .policy import DEFAULT_MODEL
from .stable_control import StableController
from .person_guard import PersonGuardMixin


class Controller(PersonGuardMixin, StableController):
    def __init__(self, model_path=None, mode="learned", settings=None, stability=None):
        model_path=Path(model_path or DEFAULT_MODEL)
        sidecar=model_path.with_suffix(".controller.json")
        config=json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.exists() else {}
        super().__init__(model_path,mode=mode,settings=settings,
                         stability=float(config.get("stability",1.0) if stability is None else stability))

