from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
import mlflow
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import mlflow.sklearn
import dagshub
dagshub.init(repo_owner='Sanket22g', repo_name='MLops2_mlflow', mlflow=True)


mlflow.set_tracking_uri("https://dagshub.com/Sanket22g/MLops2_mlflow.mlflow")


wine = load_wine()
X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                    test_size=0.2,
                                                    random_state=42)
n_estimators = 10
randm_state = 42
max_depth = 3


mlflow.set_experiment("Wine_Classification_Experiment_exp_secoundfriend")
with mlflow.start_run():
 
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=randm_state,max_depth=max_depth)
    model.fit(X_train, y_train)


    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Log the accuracy metric to MLflow
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("random_state", randm_state)
    mlflow.log_param("max_depth", max_depth)

    #confusion matrix
    cm=confusion_matrix(y_test, y_pred)
    # Plot the confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    # plt.show()

    #save plot
    plt.savefig("confusion_matrix.png")
    plt.close()
    mlflow.log_artifact("confusion_matrix.png")
    mlflow.log_artifact(__file__)
     #tag 
    mlflow.set_tags({
      "Author": "Satyarth",
      "Model": "RandomForestClassifier",
      "Dataset": "Wine Dataset",
    })
    

   #log model
    mlflow.sklearn.log_model(model, "RandomForestClassifier_Model")

    """ mlflow.sklearn.log_model(model, "RandomForestClassifier_Model"):
      
     is used to log  the trained scikit-learn model to MLflow. This allows you to save the model along
      with its parameters, metrics, and artifacts in a structured way. By logging the model,
    you can easily retrieve it later for inference or further analysis. The first argument
     is the model object itself, and the second argument is a name or path that identifies 
     the model within MLflow's tracking system. This makes it easier to manage and organize
     different models and their versions in your MLflow experiments."""

    print(f"Accuracy: {accuracy}")

#experiment and run diffrence
#experiment is a collection of runs, and a run is a single execution of a machine learning
#training process. Each run can have its own set of parameters, metrics, and artifacts, while an experiment serves as a container for organizing and grouping related runs together.
#exmple: you might have an experiment called "Wine_Classification_Experiment" that contains multiple runs, each run representing a different set of hyperparameters or model configurations for the wine classification task.
#in simple words run is try on same ml model and  diffrent parameters and experiment is collection of runs we change ml model and parameters both.
#C:/Users/sanke/AppData/Local/Programs/Python/Python313/python.exe f:/MLops2_mlflow/src/codee.py