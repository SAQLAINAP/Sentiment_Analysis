# MLOps Pipeline Setup for Sentiment Analysis Model

This project demonstrates an MLOps pipeline that includes model development, containerization, and orchestration using Kubernetes.

## Components

1. **Model Development and API Backend**
   - The sentiment analysis model is developed using scikit-learn.
   - A Flask API backend (`Backend/app.py`) serves the model for predictions.

2. **Streamlit Frontend**
   - A Streamlit app (`streamlit_app.py`) provides an interactive frontend to demonstrate the model.
   - The app loads the trained model directly and allows users to input text and get sentiment predictions.

3. **Containerization**
   - The Streamlit app is containerized using Docker.
   - The `Dockerfile` defines the container image with all dependencies.

4. **Orchestration with Kubernetes**
   - Kubernetes deployment (`k8s_deployment.yaml`) manages the container replicas.
   - Kubernetes service (`k8s_service.yaml`) exposes the Streamlit app for external access.

## How to Run

- Build the Docker image:
  ```
  docker build -t streamlit-sentiment:latest .
  ```

- Run the container locally:
  ```
  docker run -p 8501:8501 streamlit-sentiment:latest
  ```

- Deploy to Kubernetes:
  ```
  kubectl apply -f k8s_deployment.yaml
  kubectl apply -f k8s_service.yaml
  ```

## Summary

This setup demonstrates a complete MLOps pipeline from model training to deployment and orchestration, enabling scalable and interactive model serving.
