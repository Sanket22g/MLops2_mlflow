import pandas as pd 
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
from sklearn.model_selection import GridSearchCV
import mlflow
import mlflow.sklearn
import dagshub
dagshub.init(repo_owner='Sanket22g', repo_name='MLops2_mlflow', mlflow=True)


mlflow.set_tracking_uri("https://dagshub.com/Sanket22g/MLops2_mlflow.mlflow")


# Load the breast cancer wisconsin dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)
# Define the hyperparameters to tune
param_grid = {
    'n_estimators': [10, 50, 100],
    'max_depth': [None, 5, 10],
    'min_samples_split': [2, 5, 10]
}

# Create a Random Forest Classifier
rf = RandomForestClassifier(random_state=42)

# Perform Grid Search with Cross-Validation
grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
# grid_search.fit(X_train, y_train)
# # Get the best hyperparameters
# best_params = grid_search.best_params_
# print("Best Hyperparameters:", best_params)
mlflow.set_experiment("Breast_Cancer_Classification_Experiment")
with mlflow.start_run()as parents:
    grid_search.fit(X_train, y_train)
    # # Log each parameter set in its own nested run so they don't overwrite.
    # for i in range(len(grid_search.cv_results_['params'])):
    #     with mlflow.start_run(run_name=f"run_{i}", nested=True):
    #         params = grid_search.cv_results_['params'][i]
    #         mean_test_score = grid_search.cv_results_['mean_test_score'][i]
    #         mlflow.log_params(params)
    #         mlflow.log_metric("mean_test_score", mean_test_score)
            
    
    # Train the model with the best hyperparameters
    best_rf = grid_search.best_estimator_
    best_rf.fit(X_train, y_train)

    # Make predictions and evaluate the model
    y_pred = best_rf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    mlflow.log_metric("accuracy", accuracy)

    # log training and testing data
    feature_names = data.feature_names
    x_train = pd.DataFrame(X_train, columns=feature_names)
    x_test = pd.DataFrame(X_test, columns=feature_names)

    x_train["target"] = y_train
    x_test["target"] = y_test

    train_path = "train_data.csv"
    test_path = "test_data.csv"
    x_train.to_csv(train_path, index=False)
    x_test.to_csv(test_path, index=False)
    mlflow.log_artifact(train_path)
    mlflow.log_artifact(test_path)
    mlflow.sklearn.log_model(best_rf, "random_forest_model")
    mlflow.log_artifact(__file__)









