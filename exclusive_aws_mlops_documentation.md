Python Code
###########

sudo apt update
sudo apt upgrade -y

sudo apt install python3 -y

python3 --version

sudo apt install python3-pip -y

sudo apt install python3-venv -y


# config.py

class Config:
    DEBUG = True
    TESTING = False
    DATABASE_URI = 'sqlite:///my_database.db'
    SECRET_KEY = 'supersecretkey'
    API_KEY = 'your_api_key_here'

class ProductionConfig(Config):
    DEBUG = False
    DATABASE_URI = 'sqlite:///prod_database.db'

class DevelopmentConfig(Config):
    DEBUG = True
    DATABASE_URI = 'sqlite:///dev_database.db'

class TestingConfig(Config):
    TESTING = True
    DATABASE_URI = 'sqlite:///test_database.db'
    
    
    
# app.py

from config import DevelopmentConfig, ProductionConfig, TestingConfig

def create_app(config_class):
    app = {} # This would be your Flask or any other app instance in a real scenario
    app['config'] = config_class
    return app

# Example of using different configurations
if __name__ == "__main__":
    env = "development" # Change this to 'production' or 'testing' as needed

    if env == 'production':
        app = create_app(ProductionConfig)
    elif env == 'testing':
        app = create_app(TestingConfig)
    else:
        app = create_app(DevelopmentConfig)

    # Access configuration settings
    print(f"DEBUG: {app['config'].DEBUG}")
    print(f"DATABASE_URI: {app['config'].DATABASE_URI}")
    print(f"SECRET_KEY: {app['config'].SECRET_KEY}")
    print(f"API_KEY: {app['config'].API_KEY}")
    

python3 app.py

  
Docker Installation
###################

 sudo apt update
 sudo apt install ca-certificates curl gnupg lsb-release -y
 sudo mkdir -p /etc/apt/keyrings
 curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
 
 echo     "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
          $(lsb_release -cs) stable" | sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
          
 sudo apt update
 
 sudo apt install docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin -y
 
sudo systemctl start docker
sudo systemctl enable docker

 sudo docker run hello-world
 
 
 Dockerfile
 ##########
 
 docker login

 vi Dockerfile
 
 FROM python:3.8-slim
# Set the working directory in the container
WORKDIR /usr/src/app
# Copy the current directory contents into the container at /usr/src/app
COPY . .
# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
# Make port 80 available to the world outside this container
EXPOSE 80
# Define environment variable
ENV NAME=World
# Run app.py when the container launches
CMD ["python", "app.py"]
 
 
 
ls -ltr

vi requirements.txt

sudo docker build -t my-model-image .


sudo docker images

sudo docker run -p 4000:80 my-model-image

sudo docker ps

sudo docker ps -a


#############################################################


pip install pytest

vi test_example.py
 
 # test_example.py

def add(a, b):
    return a + b

def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0
    assert add(0, 0) == 0
 
python3 -m pytest --version
 
python3 -m pytest test_example.py



# Streamlit : Demonstration
===========================
pip install Streamlit

app_simple.py
=============
import streamlit as st

st.title('Hello, Streamlit!')
st.write('This is a simple Streamlit app.')

app_interactive.py
==================
import streamlit as st

st.title('Interactive Streamlit App')

name = st.text_input('Enter your name:')
if name:
    st.write(f'Hello, {name}!')

number = st.slider('Select a number:', 0, 100, 50)
st.write(f'You selected: {number}')

if st.button('Greet'):
    st.write('Greetings from Streamlit!')



Module-4 Demo-3
###############

pip install scikit-learn
pip install streamlit pandas

streamlit run app_mlops_load_data_train_model.py

vi app_mlops_load_data_train_model.py

import streamlit as st
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
housing = fetch_openml(name="house_prices", as_frame=True)
X = housing.data[["GrLivArea", "YearBuilt"]]  # Select a few features
y = housing.target

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# Streamlit app
st.title('Ames Housing Price Prediction')

GrLivArea = st.number_input('Above grade living area in square feet', value=1500)
YearBuilt = st.number_input('Original construction date', value=2000)

input_data = pd.DataFrame({'GrLivArea': [GrLivArea], 'YearBuilt': [YearBuilt]})

if st.button('Predict'):
    prediction = model.predict(input_data)
    st.write(f'Predicted House Price: ${prediction[0]:.2f}')




#######################################################################################################################################################

pip install Flask

mkdir flask_model_app
cd flask_model_app
vi app.py  # (paste the above code)

mkdir templates
vi templates/index.html  # (paste the HTML form from model.py)

vi requirements.txt  # (add Flask)
pip install -r requirements.txt


python3 app.py



app.py

from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# Load the model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/predict', methods=['POST'])
def predict():
    # Get the area from the request
    data = request.get_json()
    area = data['area']
    
    # Make prediction
    prediction = model.predict([[area]])
    
    # Send back the prediction
    return jsonify({'prediction': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)
    

model.py

from flask import Flask, request, render_template_string
import pickle

app = Flask(__name__)

# Load the trained model
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/', methods=['GET', 'POST'])
def predict():
    prediction = None
    if request.method == 'POST':
        area = float(request.form['area'])
        prediction = model.predict([[area]])[0]
    return render_template_string(HTML, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)



#######################################################################################################################################################

MLOPS Pipeline Demo (CI-CD / Docker/ ECS )



app.py 

#This server loads the saved model.pkl and exposes a /predict endpoint to receive input data and return a prediction.

from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

# 1. Initialize FastAPI app
app = FastAPI()

# 2. Define the input data structure for the API
class PredictionRequest(BaseModel):
    area: float

# 3. Load the model globally when the app starts
try:
    with open('model.pkl', 'rb') as file:
        model = pickle.load(file)
    print("ML Model loaded successfully.")
except FileNotFoundError:
    print("Error: model.pkl not found. Run train.py first.")
    model = None

# 4. Define a root endpoint (for health check)
@app.get("/")
def read_root():
    return {"status": "Model service is running"}

# 5. Define the prediction endpoint
@app.post("/predict")
def predict(request: PredictionRequest):
    if model is None:
        return {"error": "Model not loaded"}, 500

    # Get the area from the request body
    area = request.area
    
    # FastAPI expects a 2D array for single-feature models
    input_data = np.array([[area]])
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Return the prediction value
    return {"predicted_price": float(prediction[0])}

# To run locally: uvicorn app:app --reload

buildspec.yaml

version: 0.2

# 1. Environment Variables (MUST BE UPDATED)
env:
  variables:
    AWS_REGION: "ap-south-1"
    AWS_ACCOUNT_ID: "913536810155" # Replace with your AWS Account ID
    ECR_REPO_NAME: "ml-model-repo"
    IMAGE_TAG: "latest"

phases:
  install:
    commands:
      # Install python dependencies needed for the build (train.py)
      - echo "Installing dependencies..."
      - pip install --upgrade pip
      - pip install -r requirements.txt
      - pip install pytest

  pre_build:
    commands:
      - echo "Pre-build phase - Log in to ECR"
      # Login to ECR - requires AmazonEC2ContainerRegistryPowerUser policy on CodeBuild role
      - aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com

  build:
    commands:
      - echo "Build phase - Train model and build Docker image"
      # Run the training script to generate model.pkl
      - python train.py
      # Optional: Run tests here (e.g., python -m pytest)

      # Build the Docker image for the prediction API
      - docker build -t $ECR_REPO_NAME:$IMAGE_TAG .

  post_build:
    commands:
      - echo "Post-build phase - Tag and Push Docker image to ECR"
      - FULL_IMAGE_URI=$AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPO_NAME:$IMAGE_TAG
      - docker tag $ECR_REPO_NAME:$IMAGE_TAG $FULL_IMAGE_URI
      - docker push $FULL_IMAGE_URI
      - echo "Image pushed to ECR - $FULL_IMAGE_URI"

      # Create imagedefinitions.json for ECS deployment
      - echo "Creating imagedefinitions.json file..."
      - printf '[{"name":"mymlopscontainer","imageUri":"%s"}]' $FULL_IMAGE_URI > imagedefinitions.json
      # Replace mymlopscontainer with the container name defined in your ECS task definition

artifacts:
  files:
    - imagedefinitions.json
  base-directory: .
  
  
Dockerfile
##########

# Use a Python base image
FROM python:3.9-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file and install dependencies first (for better caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and the trained model
COPY . .

# Expose the port where FastAPI runs
EXPOSE 8000

# Command to run the FastAPI application using Uvicorn
# 'app:app' means look for the variable 'app' inside the file 'app.py'
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]


train.py
########

#This script simulates loading data, trains a LinearRegression model, and saves it as model.pkl.

import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LinearRegression

def train_and_save_model():
    """
    Simulates training a Linear Regression model and saving it.
    """
    print("Starting model training...")

    # 1. Create dummy data for demonstration (Area vs. Price)
    # Area (X) is a 2D array as required by Scikit-learn's fit method
    X = np.array([1000, 1500, 2000, 2500, 3000]).reshape(-1, 1)
    # Price (y) - simple linear relationship: Price = 50 * Area + 10000
    y = 50 * X.flatten() + 10000 + np.random.randn(5) * 5000 

    # 2. Initialize and train the model
    model = LinearRegression()
    model.fit(X, y)
    
    # 3. Save the trained model to model.pkl
    with open('model.pkl', 'wb') as file:
        pickle.dump(model, file)
        
    print(f"Model trained (Coeff: {model.coef_[0]:.2f}, Intercept: {model.intercept_:.2f}) and saved as model.pkl")

if __name__ == "__main__":
    train_and_save_model()







