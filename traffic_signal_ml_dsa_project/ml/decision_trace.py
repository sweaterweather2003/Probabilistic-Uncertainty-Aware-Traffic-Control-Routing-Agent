from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


class DecisionTrace:
    def __init__(self, path, pipeline="agentic", run_id=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pipeline = str(pipeline)
        self.run_id = str(run_id or uuid4())
        self._file = self.path.open("a", encoding="utf-8")

    def write(self, event):
        record = dict(event)
        record["pipeline"] = record.pop("pipeline", self.pipeline)
        record["run_id"] = self.run_id
        record["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self):
        if not self._file.closed:
            self._file.close()
