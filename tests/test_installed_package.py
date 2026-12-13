"""Saved estimators work in a fresh interpreter outside the training directory."""

import json
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd

from partition_tree.sklearn import PartitionTreeClassifier


def test_classifier_round_trip_between_processes(tmp_path):
    X = pd.DataFrame({"block": np.repeat([0.0, 1.0], 24)})
    y = np.repeat(["west", "east"], 24)
    model = PartitionTreeClassifier(max_leaves=4, random_state=3).fit(X, y)
    (tmp_path / "model.pkl").write_bytes(pickle.dumps(model))
    result = subprocess.check_output(
        [sys.executable, "-c", """
import json
import pickle
from pathlib import Path
import pandas as pd

model = pickle.loads(Path("model.pkl").read_bytes())
query = pd.DataFrame({"block": [1.0, 0.0]})
print(json.dumps([model.classes_.tolist(), model.predict_proba(query).tolist()]))
"""],
        cwd=tmp_path,
        text=True,
    )
    classes, probabilities = json.loads(result)
    np.testing.assert_array_equal(classes, ["east", "west"])
    np.testing.assert_allclose(probabilities, model.predict_proba(X.iloc[[-1, 0]]))
    np.testing.assert_array_equal(np.argmax(probabilities, axis=1), [0, 1])
