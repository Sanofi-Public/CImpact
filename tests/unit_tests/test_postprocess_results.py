import unittest
import numpy as np
import pandas as pd
from cimpact.models.base_model import BaseModel


class _DummyModel(BaseModel):
    def fit(self):
        return None

    def predict(self):
        return None, None, None, None


class TestPostprocessResults(unittest.TestCase):
    def _make_model(self, post_values):
        dates = pd.date_range("2020-01-01", periods=3 + len(post_values), freq="D")
        values = [10.0, 10.0, 10.0] + list(post_values)
        data = pd.DataFrame({"y": values}, index=dates)
        model = _DummyModel(
            data,
            pre_period=[0, 2],
            post_period=[3, 2 + len(post_values)],
            index_col="DATE",
            target_col="y",
        )
        model.preprocess_data()
        return model

    def test_positive_intervention_effect_sign(self):
        model = self._make_model([12.0, 15.0])
        forecast = np.array([10.0, 10.0])
        model.postprocess_results(
            forecast, np.array([10.0, 10.0, 10.0]), np.array([10.0] * 5), 1.96
        )

        np.testing.assert_allclose(model.inferences["point_effects"], [2.0, 5.0])
        np.testing.assert_allclose(model.inferences["cumulative_effects"], [2.0, 7.0])

    def test_negative_intervention_effect_sign(self):
        model = self._make_model([8.0, 5.0])
        forecast = np.array([[10.0], [10.0]])
        model.postprocess_results(
            forecast, np.array([10.0, 10.0, 10.0]), np.array([10.0] * 5), 1.96
        )

        np.testing.assert_allclose(model.inferences["point_effects"], [-2.0, -5.0])
        np.testing.assert_allclose(model.inferences["cumulative_effects"], [-2.0, -7.0])


if __name__ == "__main__":
    unittest.main()
