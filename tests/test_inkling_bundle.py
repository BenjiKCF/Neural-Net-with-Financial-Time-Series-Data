"""The deployed numeric bundle must retain Inkling's loop configuration."""

import json

import numpy as np
from test_bundles import metadata
from test_model import SmallDataset, small_model

from financial_ts.bundles import NumericalPredictor, create_bundle, verify_bundle
from financial_ts.model import _Windows


def test_trained_inkling_numerical_bundle_replays_recorded_loop_recipe(tmp_path):
    dataset = SmallDataset()
    kwargs = {"loop_steps": 3, "gate_rank": 4, "num_experts": 2, "top_k": 1}
    model = small_model(architecture="inkling2_mini", architecture_kwargs=kwargs).fit(dataset)
    sampler = model._features(dataset, "test", "infer")
    windows = _Windows(sampler, 2)
    features = np.stack([windows[i][0].numpy() for i in range(len(windows))])
    padding = np.stack([windows[i][1].numpy() for i in range(len(windows))])
    original = model.predict(dataset).to_numpy()
    bundle = tmp_path / "inkling-bundle"
    exported = create_bundle(
        model,
        bundle,
        feature_names=["x", "y"],
        preprocessing={"kind": "identity"},
        metadata=metadata(),
        sequence_length=4,
        fixture_features=features,
        fixture_padding=padding,
        fixture_scores=original,
    )
    recipe = json.loads((bundle / "model.json").read_text())["constructor"]
    assert recipe["architecture"] == "inkling2_mini"
    assert recipe["architecture_kwargs"] == kwargs
    assert exported["reload_parity"]["status"] == "passed"
    restored = NumericalPredictor(bundle)
    # The trainer predicts in batches of three; the bundle uses one batch.
    # Different GEMM batch shapes may round differently in float32, so apply
    # the established numerical-bundle parity tolerance in return units.
    np.testing.assert_allclose(
        restored.predict(features, padding=padding), original, rtol=0, atol=1e-7
    )
    assert verify_bundle(bundle)["bundle_id"] == exported["bundle_id"]
    assert not list(bundle.glob("*.pkl"))
