from pathlib import Path
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config():
    config_path = PROJECT_ROOT / "configs" / "lab4.yaml"

    with open(config_path, "r") as file:
        config = yaml.safe_load(file)

    return config


def get_path(path):
    return PROJECT_ROOT / path