"""Tests for official out-of-tree distributed XGBoost."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xgboost
from tributo.algorithms.api import DistributionStrategy
from tributo.data import IngestionRequest
from tributo.data.source_config import ParquetSourceConfig
from tributo.exceptions import ModelLoadError
from tributo.explainability import ExplainabilityRequest
from tributo.explainability.protocols import ExplainableModelContext
from tributo.explainability.shap import ShapAdapter
from tributo.exporting.capabilities import get_default_capability_registry
from tributo.exporting.models import (
    ArtifactFile,
    LogicalArtifact,
    ProducerInfo,
    ResolvedArtifact,
)
from tributo_algorithms_boosting import XGBOOST_DESCRIPTOR, DistributedXGBoost
from tributo_algorithms_boosting.contracts import XGBoostConfigValidator
from tributo_algorithms_boosting.native import (
    OfficialXGBoostNativeFlavor,
    OfficialXGBoostNativeValidator,
    OfficialXGBoostONNXExporter,
    OfficialXGBoostUBJExporter,
    XGBoostExplainabilityRequest,
)


def _native_xgboost_artifact(
    tmp_path: Path,
    booster: xgboost.Booster,
    feature_names: list[str] | None,
) -> ResolvedArtifact:
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "model.ubj"
    booster.save_model(model_path)
    paths = [("model.ubj", "model")]
    if feature_names is not None:
        sidecar_path = tmp_path / "feature_names.json"
        sidecar_path.write_text(json.dumps(feature_names), encoding="utf-8")
        paths.append(("feature_names.json", "config"))
    files = tuple(
        ArtifactFile(
            relative_path=name,
            sha256=hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(),
            size_bytes=(tmp_path / name).stat().st_size,
            role=role,
        )
        for name, role in paths
    )
    descriptor = LogicalArtifact(
        name="native-model",
        format="ubj",
        flavor_id="official-xgboost-native-v1",
        entrypoint="model.ubj",
        files=files,
        tree_digest=LogicalArtifact.compute_tree_digest(files),
        producer=ProducerInfo(exporter_id="official-xgboost-ubj-v1"),
    )
    return ResolvedArtifact(descriptor, tmp_path)


def _train_xgboost_booster(
    feature_names: list[str] | None,
) -> tuple[xgboost.Booster, np.ndarray]:
    features = np.asarray(
        [
            [-2.0, -1.0],
            [-1.0, -0.5],
            [-0.5, -1.0],
            [-0.2, 0.0],
            [0.2, 0.0],
            [0.5, 1.0],
            [1.0, 0.5],
            [2.0, 1.0],
        ],
        dtype=np.float32,
    )
    labels = np.asarray([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.float32)
    booster = xgboost.train(
        {
            "objective": "binary:logistic",
            "tree_method": "hist",
            "max_depth": 2,
            "nthread": 1,
            "seed": 0,
        },
        xgboost.DMatrix(features, label=labels, feature_names=feature_names),
        num_boost_round=2,
    )
    return booster, features


def test_official_xgboost_owns_the_portable_algorithm_spec() -> None:
    assert XGBOOST_DESCRIPTOR.name == "xgboost"
    assert XGBOOST_DESCRIPTOR.package_name == "tributo-algorithms"
    distribution = XGBOOST_DESCRIPTOR.registration.distribution_spec
    assert distribution is not None
    assert distribution.strategy is DistributionStrategy.FRAMEWORK_NATIVE
    assert issubclass(DistributedXGBoost, object)


def test_xgboost_wheel_owns_multi_format_delivery_plugins() -> None:
    assert OfficialXGBoostONNXExporter.exporter_id == "official-xgboost-onnx-v1"
    assert OfficialXGBoostUBJExporter.exporter_id == "official-xgboost-ubj-v1"
    assert (
        OfficialXGBoostNativeValidator.validator_id
        == "official-xgboost-native-runtime-v1"
    )
    assert OfficialXGBoostNativeFlavor.flavor_id == "official-xgboost-native-v1"
    capability = get_default_capability_registry().for_flavor(
        OfficialXGBoostNativeFlavor.flavor_id
    )
    assert "attribution.tree-shap" in capability.conditional_operations


@pytest.mark.parametrize("booster_names", [None, ["x0", "x1"]])
def test_native_ubj_flavor_predicts_with_feature_names(
    tmp_path: Path, booster_names: list[str] | None
) -> None:
    names = ["x0", "x1"]
    booster, features = _train_xgboost_booster(booster_names)
    artifact = _native_xgboost_artifact(tmp_path, booster, names)

    model = OfficialXGBoostNativeFlavor().load(
        artifact, role="native", architecture_id="xgboost"
    )
    actual = model.predict({"float_input": features})

    expected_booster = xgboost.Booster()
    expected_booster.load_model(str(artifact.entrypoint_path))
    expected_booster.feature_names = names
    expected = expected_booster.predict(xgboost.DMatrix(features, feature_names=names))
    np.testing.assert_allclose(actual["probabilities"][:, 1], expected)
    expected_labels = np.column_stack((1.0 - expected, expected)).argmax(axis=1)
    np.testing.assert_array_equal(actual["label"], expected_labels)


def test_native_ubj_flavor_preserves_feature_metadata_validation(
    tmp_path: Path,
) -> None:
    names = ["x0", "x1"]
    booster, features = _train_xgboost_booster(names)
    drifted_artifact = _native_xgboost_artifact(tmp_path, booster, ["x0", "other"])

    with pytest.raises(ModelLoadError, match="feature-name sidecar drifted"):
        OfficialXGBoostNativeFlavor().load(
            drifted_artifact, role="native", architecture_id="xgboost"
        )

    valid_artifact = _native_xgboost_artifact(tmp_path / "valid", booster, names)
    model = OfficialXGBoostNativeFlavor().load(
        valid_artifact, role="native", architecture_id="xgboost"
    )
    with pytest.raises(ValueError):
        model.predict({"float_input": np.zeros((1, 3), dtype=np.float32)})


def test_native_ubj_flavor_predicts_without_feature_metadata(tmp_path: Path) -> None:
    booster, features = _train_xgboost_booster(None)
    artifact = _native_xgboost_artifact(tmp_path, booster, None)

    model = OfficialXGBoostNativeFlavor().load(
        artifact, role="native", architecture_id="xgboost"
    )
    actual = model.predict({"float_input": features})
    expected = booster.predict(xgboost.DMatrix(features))

    np.testing.assert_allclose(actual["probabilities"][:, 1], expected)


def test_native_tree_attribution_rejects_linear_booster(tmp_path: Path) -> None:
    features = np.asarray([[0.0], [1.0], [2.0]], dtype=np.float32)
    with xgboost.config_context(verbosity=0):
        booster = xgboost.train(
            {"booster": "gblinear", "objective": "reg:squarederror", "nthread": 1},
            xgboost.DMatrix(features, label=features[:, 0]),
            num_boost_round=2,
        )
        artifact = _native_xgboost_artifact(tmp_path, booster, None)
        model = OfficialXGBoostNativeFlavor().load(
            artifact, role="native", architecture_id="xgboost"
        )
        request = SimpleNamespace(
            output_target="raw",
            output_selection="all",
            approximate=True,
            allow_approximate=True,
        )
        assert model.native_attribution_id is None
        assert not model.native_attribution_support(request).supported
        with pytest.raises(ValueError, match="does not support tree attribution"):
            model.prepare_native_attribution(
                request, feature_names=(), reference_data=None
            )


def test_xgboost_config_contract_requires_data_runtime_and_output() -> None:
    value = {
        "data": {"label_col": "label", "feature_columns": ["x0", "x1"]},
        "model": {"objective": "binary:logistic"},
        "training": {"num_rounds": 2},
        "ray": {"storage_path": "/tmp/xgboost"},
        "output": {"bundle_uri": "/tmp/xgboost-bundle"},
    }
    assert XGBoostConfigValidator().validate(value) == value


def test_xgboost_wheel_owns_native_tree_attribution_math() -> None:
    code = """
from types import SimpleNamespace
import numpy as np
import xgboost
from tributo_algorithms_boosting.native import _XGBoostModel
features = np.asarray([[-1.0, 0.0], [0.0, 1.0], [1.0, 2.0]], dtype=np.float32)
labels = np.asarray([0, 0, 1], dtype=np.float32)
booster = xgboost.train(
    {"objective": "binary:logistic", "max_depth": 2},
    xgboost.DMatrix(features, label=labels, feature_names=["x0", "x1"]),
    num_boost_round=2,
)
model = _XGBoostModel(booster, xgboost)
request = SimpleNamespace(output_target="raw", output_selection="all")
assert model.native_attribution_support(request).supported is True
prepared = model.prepare_native_attribution(
    request, feature_names=("x0", "x1"), reference_data=None
)
explanation = prepared.explain(features)
assert explanation.values.shape == (3, 2, 1)
np.testing.assert_allclose(
    explanation.values.sum(axis=1) + explanation.base_values,
    explanation.model_outputs,
    rtol=1e-5,
    atol=1e-6,
)
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr or result.stdout


@pytest.fixture
def attribution_booster_logging(booster_kind: str) -> Iterator[None]:
    if booster_kind == "dart":
        with xgboost.config_context(verbosity=0):
            yield
    else:
        yield


@pytest.mark.parametrize(
    ("task", "booster_kind"),
    [
        pytest.param("regression", "gbtree", id="regression-gbtree"),
        pytest.param("binary", "gbtree", id="binary-gbtree"),
        pytest.param("multiclass", "gbtree", id="multiclass-gbtree"),
        pytest.param("binary", "dart", id="binary-dart"),
    ],
)
def test_native_attribution_explicit_approximate_mode(
    tmp_path: Path, task: str, booster_kind: str, attribution_booster_logging: None
) -> None:
    rng = np.random.default_rng(42)
    features = rng.normal(size=(96, 3)).astype(np.float32)
    signal = features[:, 0] * features[:, 1] + features[:, 2]
    if task == "multiclass":
        labels = np.digitize(signal, [-0.5, 0.5])
    elif task == "binary":
        labels = (signal > 0).astype(np.float32)
    else:
        labels = signal
    objective = {
        "regression": "reg:squarederror",
        "binary": "binary:logistic",
        "multiclass": "multi:softprob",
    }[task]
    params = {
        "booster": booster_kind,
        "objective": objective,
        "max_depth": 3,
        "min_child_weight": 0,
        "nthread": 1,
        "seed": 42,
    }
    if task == "multiclass":
        params["num_class"] = 3
    names = ["x0", "x1", "x2"]
    matrix = xgboost.DMatrix(features, label=labels, feature_names=names)
    booster = xgboost.train(params, matrix, num_boost_round=8)
    artifact = _native_xgboost_artifact(tmp_path, booster, names)
    model = OfficialXGBoostNativeFlavor().load(
        artifact, role="native", architecture_id="xgboost"
    )
    request = XGBoostExplainabilityRequest(
        bundle_uri="/models/bundle",
        input=IngestionRequest(
            source=ParquetSourceConfig(path="/data/input.parquet"), engine="ray"
        ),
        output_target="raw_margin",
        backend="tree",
        allow_approximate=True,
        result_uri="/results/explanation",
        request_id="attribution",
    )
    context = ExplainableModelContext(
        bundle_uri=request.bundle_uri,
        model_role="native",
        artifact_name=artifact.descriptor.name,
        artifact_format=artifact.descriptor.format,
        flavor_id=artifact.descriptor.flavor_id,
        artifact_path=artifact.entrypoint_path,
        model_object=model,
        feature_names=tuple(names),
        native_attribution_id=model.native_attribution_id,
    )
    adapter = ShapAdapter()

    outputs = []
    for approximate in (False, True):
        selected = request.model_copy(update={"approximate": approximate})
        decision = adapter.supports(context, selected)
        prepared = adapter.prepare(context, selected)
        assert decision.supported
        assert (
            decision.exactness
            == prepared.exactness
            == ("approximate" if approximate else "exact")
        )
        explanation = prepared.explain(features)
        expected = booster.predict(
            matrix, pred_contribs=True, approx_contribs=approximate, strict_shape=True
        )
        np.testing.assert_allclose(
            explanation.values, expected[:, :, :-1].transpose(0, 2, 1)
        )
        np.testing.assert_allclose(explanation.base_values, expected[:, :, -1])
        np.testing.assert_allclose(
            explanation.values.sum(axis=1) + explanation.base_values,
            explanation.model_outputs,
            rtol=1e-4,
            atol=1e-5,
        )
        rows = adapter.explain_batch(
            prepared,
            features[:2],
            input_ids=("0", "1"),
            model_digest="a" * 64,
            request=selected,
        )
        assert rows
        assert {row.exactness for row in rows} == {decision.exactness}
        for row in rows:
            row_index = int(row.input_id)
            output_index = int(row.output_id.removeprefix("output_"))
            feature_index = names.index(row.feature_name)
            np.testing.assert_allclose(
                row.contribution, expected[row_index, output_index, feature_index]
            )
            np.testing.assert_allclose(
                row.base_value, expected[row_index, output_index, -1]
            )
        outputs.append(explanation.values)

    assert not np.allclose(outputs[0], outputs[1])
    default = adapter.prepare(context, request)
    assert default.exactness == "exact"
    np.testing.assert_allclose(default.explain(features).values, outputs[0])
    core_request = ExplainabilityRequest.model_validate(
        request.model_dump(exclude={"approximate"})
    )
    assert adapter.prepare(context, core_request).exactness == "exact"

    unsupported = request.model_copy(update={"output_target": "probability"})
    assert not adapter.supports(context, unsupported).supported
    with pytest.raises(ValueError, match="supports raw outputs"):
        adapter.prepare(context, unsupported)

    forbidden = request.model_copy(
        update={"approximate": True, "allow_approximate": False}
    )
    assert not adapter.supports(context, forbidden).supported
    with pytest.raises(ValueError, match="requires allow_approximate=true"):
        adapter.prepare(context, forbidden)

    selected = request.model_copy(update={"approximate": True})
    restored = XGBoostExplainabilityRequest.model_validate_json(
        selected.model_dump_json()
    )
    assert restored.approximate is True
    assert adapter.prepare(context, restored).exactness == "approximate"
