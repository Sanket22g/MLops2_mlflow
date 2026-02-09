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

mlflow.autolog()  # Enable automatic logging of parameters, metrics, and artifacts
mlflow.set_experiment("Wine_Classification_Experiment_exp_secoundfriend")
with mlflow.start_run():
 
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=randm_state,max_depth=max_depth)
    model.fit(X_train, y_train)


    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    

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
   
    mlflow.set_tags({
      "Author": "Satyarth",
      "Model": "RandomForestClassifier",
      "Dataset": "Wine Dataset",
    })
    



    print(f"Accuracy: {accuracy}")
