from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    metrics = {
        "Train Accuracy": accuracy_score(y_train, train_predictions),
        "Test Accuracy": accuracy_score(y_test, test_predictions),
        "Precision": precision_score(y_test, test_predictions, zero_division=0),
        "Recall": recall_score(y_test, test_predictions, zero_division=0),
        "F1 Score": f1_score(y_test, test_predictions, zero_division=0)
    }

    matrix = confusion_matrix(y_test, test_predictions)

    return metrics, matrix