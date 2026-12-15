from src.model import build_models
from src.utils import load_config


def test_model_creation():
    config = load_config()
    models = build_models(config)

    assert "Decision Tree" in models
    assert "Logistic Regression" in models