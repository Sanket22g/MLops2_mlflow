# MLflow Project 

## 📌 Project Overview
This project demonstrates MLflow implementation for machine learning experiment tracking, model logging, hyperparameter tuning, and remote tracking with DagsHub. It includes multiple experiments on Wine and Breast Cancer datasets using RandomForestClassifier.

---

## 🗂️ Project Structure
```
MLops2_mlflow/
├── src/
│   ├── codee.py                    # Basic MLflow tracking (local)
│   ├── auto_log.py                 # MLflow autologging with DagsHub
│   ├── codee2_remote_dagshub.py    # Remote tracking with DagsHub
│   ├── hyperparm_tuning.py         # Hyperparameter tuning with GridSearchCV
│   └── test.py                     # Local tracking server setup
├── mlruns/                         # Local MLflow tracking directory
├── train_data.csv                  # Training dataset
├── test_data.csv                   # Testing dataset
└── README.md                       # This file
```

---

## ⚡ Quick Start (5 Minutes Setup)

```bash
# 1. Clone or navigate to project
cd f:\MLops2_mlflow

# 2. Install dependencies
pip install mlflow scikit-learn pandas seaborn matplotlib dagshub

# 3. Run your first experiment
python src/codee.py

# 4. Start MLflow UI
mlflow ui

# 5. Open browser
# http://localhost:5000
```

**That's it! You now have MLflow tracking your experiments!** 🎉

---

## 🚀 All Steps Performed in This Project

### **Step 1: Basic MLflow Tracking (codee.py)**
- Loaded Wine dataset from sklearn
- Split data into train/test sets (80/20)
- Created RandomForestClassifier model
- Logged parameters (`n_estimators`, `random_state`, `max_depth`)
- Logged metrics (`accuracy`)
- Created and logged confusion matrix visualization
- Logged artifacts (confusion matrix image, source code)
- Set custom tags (Author, Model, Dataset)
- Logged the trained model using `mlflow.sklearn.log_model()`

**Key Concept:** Manual logging of parameters, metrics, and artifacts

---

### **Step 2: MLflow Autologging (auto_log.py)**
- Enabled `mlflow.autolog()` for automatic logging
- Automatically logs:
  - Model parameters
  - Training metrics
  - Model artifacts
  - Model signature
- Connected to DagsHub for remote tracking
- Created custom experiment name
- Set custom tags

**Key Concept:** Automatic logging reduces boilerplate code

---

### **Step 3: Remote Tracking with DagsHub (codee2_remote_dagshub.py)**
- Initialized DagsHub connection
- Set remote tracking URI: `https://dagshub.com/Sanket22g/MLops2_mlflow.mlflow`
- Logged experiments to cloud instead of local `mlruns` folder
- Enabled team collaboration and experiment sharing
- Manual logging of parameters, metrics, artifacts, and model

**Key Concept:** Remote tracking enables team collaboration

---

### **Step 4: Hyperparameter Tuning (hyperparm_tuning.py)**
- Used Breast Cancer dataset
- Implemented GridSearchCV for hyperparameter optimization
- Tested combinations:
  - `n_estimators`: [10, 50, 100]
  - `max_depth`: [None, 5, 10]
  - `min_samples_split`: [2, 5, 10]
- Logged best model with optimal hyperparameters
- Saved and logged training/testing datasets as CSV
- Logged all artifacts (train data, test data, source code)
- Connected to DagsHub for remote tracking

**Key Concept:** Systematic hyperparameter search with tracking

---

### **Step 5: Local Tracking Server Setup (test.py)**
- Configured local MLflow tracking server
- Set tracking URI to `http://localhost:5000`
- Prepared for running MLflow UI locally

**Key Concept:** Local server for viewing experiments via web UI

---

## 🔧 MLflow Commands & What They Do

### **Installation & Setup**

#### **Step 1: Install MLflow**
```bash
# Basic installation
pip install mlflow

# Install with extras for database support
pip install mlflow[extras]

# Install specific version
pip install mlflow==2.10.0

# Install additional dependencies
pip install dagshub          # For remote tracking
pip install boto3            # For S3 artifact storage
pip install psycopg2-binary  # For PostgreSQL backend
pip install pymysql          # For MySQL backend
```

#### **Step 2: Verify Installation**
```bash
mlflow --version
python -c "import mlflow; print(mlflow.__version__)"
```

#### **Step 3: Initialize MLflow in Your Project**
```bash
# Create project directory
mkdir mlflow_project
cd mlflow_project

# MLflow automatically creates mlruns folder when you run experiments
# Or manually create it
mkdir mlruns
```

---

### **📟 Complete MLflow Terminal Commands**

#### **1. MLflow UI Commands**

```bash
# Start MLflow UI (default port 5000)
mlflow ui

# Start UI on specific port
mlflow ui --port 8080

# Start UI with specific backend store
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Start UI with specific artifact root
mlflow ui --default-artifact-root ./artifacts

# Start UI with all options
mlflow ui --backend-store-uri sqlite:///mlflow.db \
          --default-artifact-root s3://my-bucket/mlflow \
          --host 0.0.0.0 \
          --port 5000

# Access from browser
# http://localhost:5000
```

---

#### **2. MLflow Server Commands (Production Setup)**

```bash
# Basic tracking server
mlflow server --host 0.0.0.0 --port 5000

# Tracking server with database backend (PostgreSQL)
mlflow server \
  --backend-store-uri postgresql://user:password@localhost/mlflow_db \
  --default-artifact-root s3://my-mlflow-bucket/ \
  --host 0.0.0.0 \
  --port 5000

# Tracking server with MySQL
mlflow server \
  --backend-store-uri mysql+pymysql://user:password@localhost/mlflow_db \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0

# With authentication (requires proxy setup)
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --host 127.0.0.1 \
  --port 5000

# Serve with gunicorn (production)
gunicorn -w 4 -b 0.0.0.0:5000 mlflow.server:app
```

**Why use MLflow Server?**
- Centralized tracking for teams
- Remote access from multiple machines
- Persistent storage with databases
- Production-ready deployment

---

#### **3. MLflow Experiments Commands**

```bash
# List all experiments
mlflow experiments list

# Create new experiment
mlflow experiments create --experiment-name "My_Experiment"

# Create experiment with artifact location
mlflow experiments create \
  --experiment-name "My_Experiment" \
  --artifact-location s3://bucket/path

# Search experiments
mlflow experiments search

# Delete experiment
mlflow experiments delete --experiment-id 1

# Restore deleted experiment
mlflow experiments restore --experiment-id 1

# Rename experiment
mlflow experiments rename --experiment-id 1 --new-name "New_Name"

# Get experiment details
mlflow experiments describe --experiment-id 1
```

---

#### **4. MLflow Runs Commands**

```bash
# List runs in experiment
mlflow runs list --experiment-id 1

# Search runs with filter
mlflow runs search --experiment-ids 1 \
  --filter "metrics.accuracy > 0.9"

# Describe a specific run
mlflow runs describe --run-id abc123def456

# Delete a run
mlflow runs delete --run-id abc123def456

# Restore a deleted run
mlflow runs restore --run-id abc123def456

# Export run
mlflow runs export --run-id abc123def456 --output-dir ./export

# Import run
mlflow runs import --input-dir ./export --experiment-id 1
```

---

#### **5. MLflow Models Commands**

```bash
# Serve model locally
mlflow models serve \
  -m runs:/RUN_ID/model \
  -p 5001 \
  --no-conda

# Serve with specific host
mlflow models serve \
  -m runs:/abc123/model \
  --host 0.0.0.0 \
  --port 5001

# Serve model from Model Registry
mlflow models serve \
  -m models:/model_name/Production \
  -p 5001

# Build Docker image for model
mlflow models build-docker \
  -m runs:/RUN_ID/model \
  -n my-model-image

# Predict using model
mlflow models predict \
  -m runs:/RUN_ID/model \
  -i input.json \
  -t json

# Predict with CSV input
mlflow models predict \
  -m runs:/abc123/model \
  -i data.csv \
  -t csv

# Generate model signature
mlflow models generate-input-example \
  -m runs:/RUN_ID/model
```

---

#### **6. Model Deployment Commands**

```bash
# Deploy to AWS SageMaker
mlflow sagemaker build-and-push-container
mlflow deployments create \
  -t sagemaker \
  -m runs:/RUN_ID/model \
  --name my-deployment

# Deploy to Azure ML
mlflow azureml build-image \
  -m runs:/RUN_ID/model \
  -n my-model-image

# Deploy to local Docker
mlflow models build-docker \
  -m runs:/RUN_ID/model \
  -n my-model:v1
  
docker run -p 5001:8080 my-model:v1

# Deploy to Kubernetes
mlflow models build-docker -m runs:/RUN_ID/model -n my-model:latest
kubectl apply -f deployment.yaml
```

---

#### **7. MLflow Database Setup Commands**

```bash
# Initialize PostgreSQL database
createdb mlflow_db
mlflow db upgrade postgresql://user:password@localhost/mlflow_db

# Initialize MySQL database
mysql -u root -p -e "CREATE DATABASE mlflow_db;"
mlflow db upgrade mysql+pymysql://user:password@localhost/mlflow_db

# Initialize SQLite (automatic)
mlflow ui --backend-store-uri sqlite:///mlflow.db

# Check database schema version
mlflow db current postgresql://user:password@localhost/mlflow_db

# Upgrade database schema
mlflow db upgrade sqlite:///mlflow.db
```

---

#### **8. MLflow Registry Commands**

```bash
# Register model
mlflow models register \
  -m runs:/RUN_ID/model \
  -n my_model

# List registered models
mlflow models list

# Get model versions
mlflow models versions --name my_model

# Transition model stage
mlflow models transition-stage \
  --name my_model \
  --version 1 \
  --stage Production

# Available stages: None, Staging, Production, Archived

# Delete model version
mlflow models delete-version \
  --name my_model \
  --version 1

# Update model description
mlflow models update \
  --name my_model \
  --description "Updated model description"
```

---

#### **9. MLflow Artifacts Commands**

```bash
# Download artifacts from run
mlflow artifacts download \
  --run-id abc123def \
  --dst-path ./downloaded_artifacts

# Download specific artifact
mlflow artifacts download \
  --run-id abc123def \
  --artifact-path model \
  --dst-path ./model

# Upload artifacts
mlflow artifacts upload \
  --run-id abc123def \
  --local-dir ./my_artifacts \
  --artifact-path artifacts

# List artifacts in run
mlflow artifacts list --run-id abc123def
```

---

#### **10. MLflow Projects Commands**

```bash
# Run MLflow project from Git
mlflow run https://github.com/user/repo \
  -P alpha=0.5 \
  -P l1_ratio=0.1

# Run project from local path
mlflow run ./my_project \
  -P param1=value1 \
  -P param2=value2

# Run with specific entry point
mlflow run ./my_project \
  --entry-point train \
  -P epochs=10

# Run in new environment
mlflow run ./my_project \
  --no-conda \
  --env-manager local
```

---

#### **11. MLflow GC (Garbage Collection)**

```bash
# Clean up old artifacts
mlflow gc --backend-store-uri sqlite:///mlflow.db \
  --older-than 30d

# Dry run to see what would be deleted
mlflow gc --backend-store-uri sqlite:///mlflow.db \
  --older-than 7d \
  --dry-run
```

---

#### **12. Environment Variables for MLflow**

```bash
# Set tracking URI
export MLFLOW_TRACKING_URI=http://localhost:5000

# Set experiment name
export MLFLOW_EXPERIMENT_NAME="My_Experiment"

# Set artifact location
export MLFLOW_ARTIFACT_ROOT=s3://my-bucket/mlflow

# For Windows (PowerShell)
$env:MLFLOW_TRACKING_URI="http://localhost:5000"

# For Windows (CMD)
set MLFLOW_TRACKING_URI=http://localhost:5000

# AWS credentials for S3
export AWS_ACCESS_KEY_ID=your_access_key
export AWS_SECRET_ACCESS_KEY=your_secret_key
export AWS_DEFAULT_REGION=us-east-1

# Azure credentials
export AZURE_STORAGE_CONNECTION_STRING="your_connection_string"
export AZURE_STORAGE_ACCESS_KEY="your_access_key"
```

---

#### **13. Testing Model API**

```bash
# After serving model with: mlflow models serve -m runs:/RUN_ID/model -p 5001

# Test with curl (JSON)
curl -X POST http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_split": {"columns": ["x"], "data": [[1], [2]]}}'

# Test with curl (CSV)
curl -X POST http://localhost:5001/invocations \
  -H "Content-Type: text/csv" \
  --data-binary @input.csv

# Health check
curl http://localhost:5001/ping

# Get model version
curl http://localhost:5001/version
```

---

#### **14. MLflow Configuration**

```bash
# Create MLflow config file
cat > ~/.mlflow/config.yaml << EOF
tracking_uri: http://localhost:5000
default_artifact_root: s3://my-bucket/mlflow
experiment_name: Default
EOF

# Use config in Python
# MLflow automatically reads from ~/.mlflow/config.yaml
```

---

#### **15. Complete Setup Workflow Example**

```bash
# 1. Create project directory
mkdir mlflow_demo && cd mlflow_demo

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install mlflow scikit-learn pandas

# 4. Create Python script
cat > train.py << 'EOF'
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("iris_experiment")

with mlflow.start_run():
    X, y = load_iris(return_X_y=True)
    model = RandomForestClassifier()
    model.fit(X, y)
    mlflow.sklearn.log_model(model, "model")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("dummy_score", 0.95)
EOF

# 5. Start MLflow server (in separate terminal)
mlflow server --host 0.0.0.0 --port 5000

# 6. Run training script
python train.py

# 7. View in browser
# Open http://localhost:5000

# 8. Serve the model
mlflow models serve -m runs:/RUN_ID/model -p 5001

# 9. Make prediction
curl -X POST http://localhost:5001/invocations \
  -H "Content-Type: application/json" \
  -d '{"dataframe_split": {"columns": ["a","b","c","d"], "data": [[5.1,3.5,1.4,0.2]]}}'
```

---

### **🗄️ Backend Storage Options**

| Backend Type | URI Format | Use Case |
|-------------|------------|----------|
| Local File System | `file:///path/to/mlruns` | Development, single user |
| SQLite | `sqlite:///mlflow.db` | Development, small teams |
| PostgreSQL | `postgresql://user:pass@host/db` | Production, teams |
| MySQL | `mysql+pymysql://user:pass@host/db` | Production, teams |
| SQL Server | `mssql+pyodbc://user:pass@host/db` | Enterprise |

### **📦 Artifact Storage Options**

| Storage Type | URI Format | Use Case |
|-------------|------------|----------|
| Local | `./mlruns` or `/absolute/path` | Development |
| S3 | `s3://bucket-name/path` | AWS deployments |
| Azure Blob | `wasbs://container@account.blob.core.windows.net/path` | Azure deployments |
| Google Cloud | `gs://bucket-name/path` | GCP deployments |
| HDFS | `hdfs://namenode:port/path` | Big data clusters |
| FTP | `ftp://user:pass@host/path` | Legacy systems |
| SFTP | `sftp://user:pass@host/path` | Secure transfers |

---

### **Core MLflow Functions**

#### **Experiment Management**

```python
mlflow.set_experiment("experiment_name")
```
- Creates or sets an experiment
- Groups related runs together
- Organizes different model types or approaches

```python
mlflow.create_experiment("new_experiment")
```
- Explicitly creates a new experiment
- Returns experiment ID

---

#### **Run Management**

```python
with mlflow.start_run():
    # Your ML code here
```
- Starts a new run within current experiment
- Automatically ends run when block exits
- Each run represents one execution/training

```python
with mlflow.start_run(run_name="specific_run"):
    # Your code
```
- Start run with custom name

```python
with mlflow.start_run(nested=True):
    # Child run code
```
- Create nested runs (e.g., for cross-validation folds)

---

#### **Logging Parameters**

```python
mlflow.log_param("param_name", value)
```
- Log a single parameter (e.g., learning_rate=0.01)
- Parameters are inputs to your model

```python
mlflow.log_params({"param1": value1, "param2": value2})
```
- Log multiple parameters at once
- More efficient than logging individually

---

#### **Logging Metrics**

```python
mlflow.log_metric("metric_name", value)
```
- Log a single metric (e.g., accuracy, loss)
- Metrics are outputs/results of your model

```python
mlflow.log_metric("loss", loss_value, step=epoch)
```
- Log metric at specific step (useful for tracking training progress)

```python
mlflow.log_metrics({"accuracy": 0.95, "f1_score": 0.93})
```
- Log multiple metrics at once

---

#### **Logging Artifacts**

```python
mlflow.log_artifact("file_path")
```
- Log a single file (images, CSVs, models, code files)
- Stored in run's artifact directory

```python
mlflow.log_artifacts("directory_path")
```
- Log entire directory of files

```python
mlflow.log_figure(fig, "plot_name.png")
```
- Log matplotlib figure directly without saving to disk

```python
mlflow.log_dict({"key": "value"}, "config.json")
```
- Log dictionary as JSON file

```python
mlflow.log_text("text content", "notes.txt")
```
- Log text content directly

---

#### **Logging Models**

```python
mlflow.sklearn.log_model(model, "model_name")
```
- Log scikit-learn model
- Includes model + metadata + dependencies

```python
mlflow.sklearn.log_model(
    model, 
    "model",
    registered_model_name="production_model"
)
```
- Log and register model in Model Registry

```python
mlflow.log_model(model, "model", signature=signature)
```
- Log with input/output signature for validation

**Support for other frameworks:**
- `mlflow.tensorflow.log_model()` - TensorFlow/Keras
- `mlflow.pytorch.log_model()` - PyTorch
- `mlflow.xgboost.log_model()` - XGBoost
- `mlflow.lightgbm.log_model()` - LightGBM

---

#### **Autologging**

```python
mlflow.autolog()
```
- Automatically log parameters, metrics, and models
- Works with sklearn, TensorFlow, PyTorch, XGBoost, etc.
- Reduces boilerplate code significantly

```python
mlflow.sklearn.autolog()
```
- Framework-specific autologging
- More control over what gets logged

**What autolog captures:**
- Model parameters
- Training metrics
- Model artifacts
- Model signature
- Training code
- Requirements

---

#### **Tagging**

```python
mlflow.set_tag("key", "value")
```
- Add single tag (metadata) to run
- Useful for filtering/organizing runs

```python
mlflow.set_tags({
    "Author": "John Doe",
    "Model": "RandomForest",
    "Dataset": "Wine"
})
```
- Add multiple tags at once
- Searchable in UI

---

#### **Remote Tracking**

```python
mlflow.set_tracking_uri("http://remote-server:5000")
```
- Set remote tracking server
- All logs sent to remote server

```python
mlflow.set_tracking_uri("https://dagshub.com/user/repo.mlflow")
```
- Track to DagsHub cloud
- Enable team collaboration

```python
import dagshub
dagshub.init(repo_owner='username', repo_name='repo', mlflow=True)
```
- Initialize DagsHub integration
- Automatic authentication and setup

---

#### **Loading Models**

```python
model = mlflow.sklearn.load_model("runs:/RUN_ID/model")
```
- Load model from specific run

```python
model = mlflow.sklearn.load_model("models:/model_name/production")
```
- Load model from Model Registry by stage

```python
model = mlflow.pyfunc.load_model("runs:/RUN_ID/model")
```
- Load as generic Python function (works with any framework)

---

#### **Model Registry**

```python
mlflow.register_model("runs:/RUN_ID/model", "model_name")
```
- Register model in Model Registry
- Enable versioning and staging

```python
client = mlflow.tracking.MlflowClient()
client.transition_model_version_stage(
    name="model_name",
    version=1,
    stage="Production"
)
```
- Transition model to different stage (Staging, Production, Archived)

---

### **Advanced Commands**

```python
mlflow.search_runs(experiment_ids=["1"])
```
- Search and retrieve runs programmatically
- Returns pandas DataFrame

```python
mlflow.get_run(run_id)
```
- Get details of specific run

```python
mlflow.delete_run(run_id)
```
- Delete a run

```python
mlflow.delete_experiment(experiment_id)
```
- Delete an experiment

---

## 📊 Experiment vs Run - Key Difference

### **Experiment**
- **Container** for organizing related runs
- Groups similar ML tasks together
- Example: "Wine_Classification_Experiment"
- Can contain multiple runs with different parameters/models

### **Run**
- **Single execution** of ML training
- One specific attempt with specific parameters
- Example: RandomForest with n_estimators=10, max_depth=3
- Logs metrics, parameters, artifacts for this specific attempt

**Analogy:**
- **Experiment** = A research paper topic
- **Run** = An individual experiment/trial for that paper

**Simple Definition:**
- **Run** = Try same ML model with different parameters
- **Experiment** = Collection of runs (can change both model and parameters)

---

## 🎯 Interview Q&A

### **Q1: What is MLflow?**
**A:** MLflow is an open-source platform for managing the end-to-end machine learning lifecycle. It provides tools for experiment tracking, model packaging, deployment, and model registry.

### **Q2: What are the main components of MLflow?**
**A:**
1. **MLflow Tracking** - Log parameters, metrics, artifacts, code
2. **MLflow Projects** - Package code in reproducible format
3. **MLflow Models** - Deploy models in various serving environments
4. **MLflow Model Registry** - Centralized model store for versioning and staging

### **Q3: What's the difference between parameters and metrics?**
**A:**
- **Parameters**: Inputs/configurations you set (n_estimators, learning_rate)
- **Metrics**: Outputs/results you measure (accuracy, loss, F1-score)

### **Q4: Why use remote tracking with DagsHub?**
**A:**
- Team collaboration
- Centralized experiment storage
- No need to share local mlruns folder
- Accessible from anywhere
- Built-in visualization and comparison tools

### **Q5: What does mlflow.autolog() do?**
**A:** Automatically logs parameters, metrics, model artifacts, and signatures without explicit logging calls. Supports sklearn, TensorFlow, PyTorch, XGBoost, and more.

### **Q6: How do you compare different runs?**
**A:** 
- Use MLflow UI: Select multiple runs → Compare button
- Programmatically: `mlflow.search_runs()` returns DataFrame for analysis
- View side-by-side metrics, parameters, and visualizations

### **Q7: What artifacts can you log?**
**A:**
- Images (plots, confusion matrices)
- Source code files
- Datasets (CSV, JSON)
- Models
- Configuration files
- Any file type

### **Q8: How do you deploy a logged model?**
**A:**
```bash
# Serve locally
mlflow models serve -m runs:/RUN_ID/model -p 5001

# Deploy to AWS SageMaker
mlflow sagemaker deploy -m runs:/RUN_ID/model

# Deploy to Azure ML
mlflow azureml deploy -m runs:/RUN_ID/model
```

### **Q9: What's the benefit of Model Registry?**
**A:**
- Version control for models
- Stage transitions (Staging → Production)
- Model lineage tracking
- Centralized model management
- Annotations and descriptions

### **Q10: How do you handle nested runs?**
**A:** Use `nested=True` in `start_run()` for parent-child relationships, like logging cross-validation folds or ensemble members:
```python
with mlflow.start_run():  # Parent
    with mlflow.start_run(nested=True):  # Child
        # Log fold results
```

---

## 🔍 Best Practices Used in This Project

1. ✅ **Organized Experiments** - Clear naming conventions
2. ✅ **Comprehensive Logging** - Parameters, metrics, artifacts, models
3. ✅ **Custom Tags** - For better organization and searchability
4. ✅ **Remote Tracking** - DagsHub integration for collaboration
5. ✅ **Artifact Logging** - Visualizations and source code
6. ✅ **Model Versioning** - All models logged with metadata
7. ✅ **Hyperparameter Tuning** - Systematic grid search with tracking
8. ✅ **Dataset Logging** - Train/test data saved as artifacts

---

## 🚀 How to Run This Project

### **1. Install Dependencies**
```bash
pip install mlflow scikit-learn pandas seaborn matplotlib dagshub
```

### **2. Run Basic Tracking (Local)**
```bash
python src/codee.py
```

### **3. Run Autologging**
```bash
python src/auto_log.py
```

### **4. Run Hyperparameter Tuning**
```bash
python src/hyperparm_tuning.py
```

### **5. View Experiments in UI**
```bash
mlflow ui
```
Open browser: `http://localhost:5000`

---

## 📈 Project Results

### **Experiment 1: Wine Classification**
- **Dataset**: Wine (178 samples, 13 features)
- **Model**: RandomForestClassifier
- **Best Accuracy**: ~97%
- **Tracked**: 5+ runs with different parameters

### **Experiment 2: Breast Cancer Classification**
- **Dataset**: Breast Cancer (569 samples, 30 features)
- **Model**: RandomForestClassifier with GridSearchCV
- **Hyperparameter Combinations Tested**: 27 (3×3×3)
- **Best Parameters**: Logged in MLflow

---

## 🔗 Important Links

- **MLflow Documentation**: https://mlflow.org/docs/latest/index.html
- **DagsHub**: https://dagshub.com/
- **This Project on DagsHub**: https://dagshub.com/Sanket22g/MLops2_mlflow

---

## 📝 Quick Reference Cheat Sheet

| Task | Command |
|------|---------|
| Start UI | `mlflow ui` |
| Set experiment | `mlflow.set_experiment("name")` |
| Start run | `with mlflow.start_run():` |
| Log parameter | `mlflow.log_param("key", value)` |
| Log metric | `mlflow.log_metric("key", value)` |
| Log artifact | `mlflow.log_artifact("file.png")` |
| Log model | `mlflow.sklearn.log_model(model, "name")` |
| Autolog | `mlflow.autolog()` |
| Set tags | `mlflow.set_tags({"key": "value"})` |
| Remote tracking | `mlflow.set_tracking_uri(uri)` |
| Load model | `mlflow.sklearn.load_model("runs:/ID/model")` |

---

## 🎓 Interview Tips

1. **Understand the workflow**: Experiment → Run → Log → Track → Compare
2. **Know the difference**: Parameters vs Metrics vs Artifacts
3. **Explain autolog benefits**: Less code, automatic logging
4. **Practice deploying models**: Show you can serve models
5. **Understand Model Registry**: Versioning and staging concepts
6. **Know remote tracking**: Why DagsHub/cloud tracking matters
7. **Explain reproducibility**: How MLflow ensures it
8. **Be ready to demo**: Run MLflow UI and navigate experiments

---

## � Troubleshooting Common Issues

### **Issue 1: MLflow UI not starting**
```bash
# Error: Address already in use
# Solution: Kill process using port 5000 or use different port

# Windows
netstat -ano | findstr :5000
taskkill /PID <PID> /F

# Linux/Mac
lsof -ti:5000 | xargs kill -9

# Or use different port
mlflow ui --port 8080
```

### **Issue 2: Cannot connect to tracking server**
```python
# Check if server is running
curl http://localhost:5000/health

# Set tracking URI explicitly
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")
```

### **Issue 3: Artifacts not logging**
```python
# Ensure file exists before logging
import os
if os.path.exists("plot.png"):
    mlflow.log_artifact("plot.png")
else:
    print("File not found!")

# Check artifact location
print(mlflow.get_artifact_uri())
```

### **Issue 4: Permission denied on mlruns folder**
```bash
# Windows
icacls mlruns /grant Everyone:(OI)(CI)F

# Linux/Mac
chmod -R 755 mlruns
```

### **Issue 5: Database connection errors**
```bash
# For PostgreSQL
pip install psycopg2-binary
mlflow db upgrade postgresql://user:pass@localhost/mlflow_db

# For MySQL
pip install pymysql
mlflow db upgrade mysql+pymysql://user:pass@localhost/mlflow_db
```

### **Issue 6: Model serving fails**
```bash
# Check if port is available
netstat -an | grep 5001

# Serve without conda (faster)
mlflow models serve -m runs:/RUN_ID/model -p 5001 --no-conda

# Check model can be loaded
python -c "import mlflow; model = mlflow.sklearn.load_model('runs:/RUN_ID/model'); print(model)"
```

### **Issue 7: DagsHub connection issues**
```python
# Ensure dagshub is installed
pip install dagshub

# Check credentials
import dagshub
dagshub.auth.add_app_token(token="your_token")

# Explicitly set tracking URI
mlflow.set_tracking_uri("https://dagshub.com/user/repo.mlflow")
```

### **Issue 8: Runs not appearing in UI**
```bash
# Refresh browser
# Check correct experiment is selected
# Verify backend storage is correct

mlflow ui --backend-store-uri file:///absolute/path/to/mlruns
```

### **Issue 9: Large artifact upload fails**
```python
# Increase timeout for large files
import mlflow
mlflow.set_tracking_uri("http://localhost:5000")

# For S3, increase multipart threshold
import os
os.environ["AWS_S3_MULTIPART_THRESHOLD"] = "5GB"
```

### **Issue 10: Experiment name already exists**
```python
# Get existing experiment
experiment = mlflow.get_experiment_by_name("My_Experiment")

# Or set experiment (creates if not exists)
mlflow.set_experiment("My_Experiment")

# Or use unique names with timestamps
import time
mlflow.set_experiment(f"Experiment_{int(time.time())}")
```

---

## 📚 Additional Resources for Learning

### **Official Documentation**
- MLflow Docs: https://mlflow.org/docs/latest/
- MLflow GitHub: https://github.com/mlflow/mlflow
- MLflow Tracking: https://mlflow.org/docs/latest/tracking.html

### **Video Tutorials**
- MLflow Tutorial: Search "MLflow tutorial" on YouTube
- DagsHub MLflow Guide: https://dagshub.com/docs/integration_guide/mlflow/

### **Community**
- MLflow Slack: Join MLflow community
- Stack Overflow: Tag `mlflow`
- GitHub Issues: Report bugs/questions

### **Related Tools to Learn**
- **DVC** - Data Version Control
- **Weights & Biases** - Experiment tracking alternative
- **Kubeflow** - ML workflows on Kubernetes
- **Apache Airflow** - Workflow orchestration
- **Docker** - Containerization for deployment

---

## 📊 MLflow Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     MLflow Architecture                      │
└─────────────────────────────────────────────────────────────┘

   ┌──────────────┐         ┌──────────────┐
   │  ML Script   │────────▶│  MLflow API  │
   └──────────────┘         └──────┬───────┘
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
             ┌──────▼─────┐  ┌────▼─────┐  ┌────▼─────┐
             │ Parameters │  │ Metrics  │  │ Artifacts│
             └──────┬─────┘  └────┬─────┘  └────┬─────┘
                    │              │              │
                    └──────────────┼──────────────┘
                                   │
                         ┌─────────▼─────────┐
                         │  Tracking Server  │
                         └─────────┬─────────┘
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
            ┌───────▼───────┐  ┌──▼─────────┐ ┌─▼──────────┐
            │ Backend Store │  │ Artifact   │ │ Model      │
            │ (DB/File)     │  │ Store (S3) │ │ Registry   │
            └───────────────┘  └────────────┘ └────────────┘
                                   
                         ┌─────────────────┐
                         │   MLflow UI     │
                         │ (localhost:5000)│
                         └─────────────────┘
```

---

## 🎯 MLflow Interview Questions & Detailed Answers

### **Q11: How does MLflow handle model versioning?**
**A:** MLflow Model Registry maintains versions automatically. Each registered model gets incremented version numbers (v1, v2, v3...). You can transition versions through stages (None → Staging → Production → Archived) and each version stores complete model metadata, training parameters, and lineage.

### **Q12: What's the difference between tracking server and tracking URI?**
**A:** 
- **Tracking URI**: The location where MLflow stores experiment data (can be local file, database, or remote server)
- **Tracking Server**: A standalone server process that handles incoming tracking requests and stores them in backend storage

### **Q13: How do you ensure reproducibility with MLflow?**
**A:**
1. Log all parameters and hyperparameters
2. Log code version/git commit using `mlflow.log_artifact(__file__)`
3. Log environment dependencies (conda.yaml, requirements.txt)
4. Log input data or data version
5. Use MLflow Projects with conda environments
6. Set random seeds and log them

### **Q14: Can you run multiple experiments simultaneously?**
**A:** Yes! Each Python process can run independent experiments. Use different experiment names or IDs. Nested runs allow hierarchical tracking within single experiment.

### **Q15: How do you handle large datasets in MLflow?**
**A:**
- Don't log entire datasets as artifacts for large data
- Log data version/hash/URL instead
- Use external data versioning (DVC, Git LFS)
- Log data samples for validation
- Store data in S3/Azure and log the path

### **Q16: What backends does MLflow support for production?**
**A:**
- **Tracking**: PostgreSQL, MySQL, SQL Server, SQLite
- **Artifacts**: S3, Azure Blob, GCS, HDFS, NFS, SFTP
- **Model Serving**: AWS SageMaker, Azure ML, local REST API, Docker

### **Q17: How do you compare experiments across different machines?**
**A:** 
1. Use remote tracking server with database backend
2. Use cloud services like DagsHub, Databricks
3. Export/import runs using MLflow APIs
4. Share backend storage location (S3, NFS)

### **Q18: What's autolog limitations?**
**A:**
- Only works with supported frameworks (sklearn, TensorFlow, PyTorch, XGBoost, etc.)
- May log too much information (can be resource-intensive)
- Less control over what gets logged
- Might miss custom metrics or artifacts
- Solution: Combine autolog with manual logging

### **Q19: How do you deploy MLflow model in production?**
**A:**
```bash
# Option 1: REST API
mlflow models serve -m models:/my_model/Production -p 5000

# Option 2: Docker
mlflow models build-docker -m models:/my_model/Production -n my-model:v1
docker run -p 5000:8080 my-model:v1

# Option 3: Cloud (AWS)
mlflow deployments create -t sagemaker -m models:/my_model/Production

# Option 4: Batch scoring
mlflow models predict -m models:/my_model/Production -i data.csv
```

### **Q20: What are MLflow Projects and when to use them?**
**A:** MLflow Projects package ML code in reusable, reproducible format with:
- `MLproject` file defining entry points
- Dependencies (conda.yaml or requirements.txt)
- Parameters and outputs

Use cases:
- Sharing code with team
- Reproducible experiments
- CI/CD pipelines
- Hyperparameter sweeps

---

## �📧 Author
- **Name**: Sanket22g (Satyarth)
- **Project**: MLflow Experiment Tracking and Model Management

---

## 📄 License
This project is for educational and interview preparation purposes.

---



