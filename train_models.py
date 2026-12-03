# 
# Vanesska Hall and Jaspreet Sahota
# CS 120
# 
# This file trains MLP and Random Forest models across random seeds.
#
# ------------------------------------------------------------------
from preprocess_data import X_train_scaled, X_val_scaled, y_train, y_val, y_test, X_train, X_val, X_test_scaled, X_test

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, log_loss

# Now training 40 MMLP models
mlp_models = []
mlp_accuracies = []
mlp_validation_loss = []
mlp_test_loss = []

for random_seed in range(40):
    cur_mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver='adam',
        max_iter=1000,
        random_state=random_seed
    )

    cur_mlp.fit(X_train_scaled, y_train)

# creation of log_loss metrics --> refine uniformity of accuracy score by granularizing for probablistic predictions
    predictions = cur_mlp.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, predictions)
    valpredictions = cur_mlp.predict_proba(X_val_scaled)
    val_loss_accuracy = log_loss(y_val, valpredictions, labels=[0,1])
    testpredictions = cur_mlp.predict_proba(X_test_scaled)
    test_loss_accuracy = log_loss(y_test, testpredictions, labels=[0,1])

    mlp_models.append(cur_mlp)
    mlp_accuracies.append(accuracy)
    mlp_validation_loss.append(val_loss_accuracy)
    mlp_test_loss.append(test_loss_accuracy)

    print(f"Seed {random_seed + 1} has an accuracy of {test_loss_accuracy}")


# Now training 40 Random Forest models
random_forest_models = []
random_forest_accuracies = []
random_forest_validation_loss = []
random_forest_test_loss = []

for random_seed in range(40):
    cur_forest = RandomForestClassifier(
        n_estimators=100,
        random_state=random_seed
    )

    cur_forest.fit(X_train, y_train)

    predictions = cur_forest.predict(X_val)
    accuracy = accuracy_score(y_val, predictions)
    valpredictions = cur_forest.predict_proba(X_val)
    val_loss_accuracy = log_loss(y_val, valpredictions, labels=[0,1])
    testpredictions = cur_forest.predict_proba(X_test)
    test_loss_accuracy = log_loss(y_test, testpredictions, labels=[0,1])

    random_forest_models.append(cur_forest)
    random_forest_accuracies.append(accuracy)
    random_forest_validation_loss.append(val_loss_accuracy)
    random_forest_test_loss.append(test_loss_accuracy)
    
    print(f"Seed {random_seed + 1} has an accuracy of {test_loss_accuracy}")

RESULTS = {
    "rf": dict(models=random_forest_models, val_loss=random_forest_validation_loss,
                test_loss=random_forest_test_loss, test_acc=random_forest_accuracies, scaled=True),
    "mlp":  dict(models=mlp_models, val_loss=mlp_validation_loss,
                test_loss=mlp_test_loss, test_acc=mlp_accuracies, scaled=False),
}