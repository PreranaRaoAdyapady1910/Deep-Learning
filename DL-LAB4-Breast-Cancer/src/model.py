from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_models(config):
    dt = DecisionTreeClassifier(
        **config["models"]["decision_tree"]
    )

    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            **config["models"]["logistic_regression"]
        ))
    ])

    return {
        "Decision Tree": dt,
        "Logistic Regression": lr
    }