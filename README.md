# Sentiment Analysis Application

A full-stack sentiment analysis application built with Streamlit frontend and Flask backend, containerized with Docker and deployable on Kubernetes.

## 🚀 Features

- **Real-time Sentiment Analysis**: Analyze text sentiment using machine learning
- **Interactive Web Interface**: User-friendly Streamlit frontend
- **RESTful API**: Flask backend with API endpoints
- **Containerized Deployment**: Docker support for easy deployment
- **Kubernetes Ready**: K8s deployment and service configurations
- **Scalable Architecture**: Microservices-based design

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐
│   Streamlit     │    │     Flask       │
│   Frontend      │◄──►│    Backend      │
│   (Port 8501)   │    │   (Port 5000)   │
└─────────────────┘    └─────────────────┘
         │                       │
         └───────────────────────┘
                    │
            ┌─────────────────┐
            │  ML Model       │
            │  (sentiment     │
            │   classifier)   │
            └─────────────────┘
```

## 📋 Prerequisites

- Python 3.8+
- Docker (optional)
- Kubernetes cluster (for K8s deployment)

## 🛠️ Installation

### Local Development

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd streamlit-flask-app
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   # On Windows
   venv\Scripts\activate
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

### Docker Deployment

1. **Build the Docker image**
   ```bash
   docker build -t sentiment-app .
   ```

2. **Run the container**
   ```bash
   docker run -p 8501:8501 -p 5000:5000 sentiment-app
   ```

### Kubernetes Deployment

1. **Apply the deployment**
   ```bash
   kubectl apply -f k8s_deployment.yaml
   ```

2. **Apply the service**
   ```bash
   kubectl apply -f k8s_service.yaml
   ```

## 🚀 Usage

### Running Locally

1. **Start the Flask backend**
   ```bash
   cd Backend
   python app.py
   ```

2. **Start the Streamlit frontend** (in a new terminal)
   ```bash
   streamlit run streamlit_app.py
   ```

3. **Access the application**
   - Frontend: http://localhost:8501
   - Backend API: http://localhost:5000

### API Endpoints

- `POST /predict` - Analyze sentiment of provided text
- `GET /health` - Health check endpoint

### Example API Usage

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I love this product!"}'
```

## 📁 Project Structure

```
streamlit-flask-app/
├── Backend/
│   ├── app.py                 # Flask backend application
│   └── sentiment_model.joblib # Trained ML model
├── dataset/
│   └── sentiment_analysis.csv # Training dataset
├── k8s_deployment.yaml        # Kubernetes deployment config
├── k8s_service.yaml          # Kubernetes service config
├── Dockerfile                # Docker configuration
├── requirements.txt          # Python dependencies
├── streamlit_app.py          # Streamlit frontend
├── sentiment_model.joblib    # ML model (duplicate)
├── .gitignore               # Git ignore rules
├── .dockerignore            # Docker ignore rules
├── .env.example             # Environment variables template
└── README.md                # This file
```

## 🧪 Testing

```bash
# Run tests (when implemented)
python -m pytest tests/

# Test API endpoints
curl -X GET http://localhost:5000/health
```

## 🔧 Configuration

### Environment Variables

See `.env.example` for all available configuration options.

Key variables:
- `FLASK_PORT`: Port for Flask backend (default: 5000)
- `STREAMLIT_PORT`: Port for Streamlit frontend (default: 8501)
- `MODEL_PATH`: Path to the trained model file

### Model Configuration

The application uses a pre-trained sentiment analysis model stored in `sentiment_model.joblib`. To retrain or update the model:

1. Prepare your dataset in the same format as `dataset/sentiment_analysis.csv`
2. Train your model and save it as a joblib file
3. Update the `MODEL_PATH` environment variable

## 🐛 Troubleshooting

### Common Issues

1. **Port already in use**
   - Change ports in environment variables
   - Kill existing processes: `pkill -f streamlit` or `pkill -f flask`

2. **Model not found**
   - Ensure `sentiment_model.joblib` exists in the correct path
   - Check `MODEL_PATH` environment variable

3. **Dependencies issues**
   - Update pip: `pip install --upgrade pip`
   - Reinstall requirements: `pip install -r requirements.txt --force-reinstall`

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📞 Support

For questions and support:
- Create an issue in the repository
- Contact: [your-email@example.com]

## 🔮 Future Enhancements

- [ ] Add user authentication
- [ ] Implement model retraining pipeline
- [ ] Add more ML models for comparison
- [ ] Implement caching for better performance
- [ ] Add comprehensive test suite
- [ ] Monitor and logging integration
- [ ] CI/CD pipeline setup
