import pandas as pd
from sklearn.model_selection import train_test_split


def load_and_preprocess_data(config, project_root):
    file_path = project_root / config["data"]["path"]
    df = pd.read_csv(file_path)

    columns_to_drop = config["data"]["drop_columns"]

    for col in columns_to_drop:
        if col in df.columns:
            df = df.drop(columns=col)

    target = config["data"]["target_column"]

    df[target] = df[target].map({
        config["data"]["benign_label"]: 0,
        config["data"]["malignant_label"]: 1
    })

    X = df.drop(columns=[target])
    y = df[target]

    if config["data"]["stratify"]:
        stratify_value = y
    else:
        stratify_value = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config["data"]["test_size"],
        random_state=config["seed"],
        stratify=stratify_value
    )

    return (X_train, X_test, y_train, y_test), df