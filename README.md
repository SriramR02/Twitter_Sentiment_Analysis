# Twitter Sentiment Analysis

 

This project performs sentiment analysis on tweets using **Natural Language Processing (NLP)** and **Machine Learning (ML)** models. The application is built with **Streamlit** for the frontend and **FastAPI** for the backend.

---

## Table of Contents
- Introduction
- Features
- Installation
- Usage
- API Endpoints
- Technologies Used
- Contributing
- License

---

## Introduction
Twitter Sentiment Analysis is a project that analyzes the sentiment of tweets. It classifies tweets into positive, negative, or neutral sentiments using NLP techniques and ML models. The project includes a web interface built with Streamlit and a backend API built with FastAPI.

---

## Features
- Analyze sentiment of tweets in real-time
- Upload saved Xquik tweet CSV exports for batch preview
- Visualize sentiment distribution
- Interactive web interface
- RESTful API for sentiment analysis

---

## Installation

1. Create and activate a virtual environment:
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows use `venv\Scripts\activate`
    ```

2. Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

---

## Usage
1. Start the FastAPI backend server:
    ```bash
    uvicorn api.main:app --reload
    ```

2. Start the Streamlit frontend:
    ```bash
    streamlit run app/app.py
    ```

3. Open your browser and go to `http://localhost:8501` to access the Streamlit interface.

4. If `trained_model.pkl`, `vectorizer.pkl`, or `processed_twitter_data.csv` are missing,
   run the training and preprocessing steps first. The app opens with warnings instead
   of failing at startup when those generated files are absent.

### Analyze Saved Xquik Exports

The Streamlit app accepts saved Xquik tweet CSV exports in the Analyze Tweet page.
Upload a CSV with one of these text columns:

- `tweet_text`
- `full_text`
- `text`
- `content`
- `body`

Optional metadata columns such as `tweet_id`, `username`, and `created_at` are preserved
in the preview table before sentiment analysis.

---

## API Endpoints
- `POST /analyze`: Analyze the sentiment of a tweet.
    - Request body:
        ```json
        {
            "text": "Your tweet text here"
        }
        ```
    - Response:
        ```json
        {
            "sentiment": "Positive" or "Negative"
        }
        ```

---

## Technologies Used
- **NLP**: Natural Language Processing techniques for text analysis
- **ML**: Machine Learning models for sentiment classification
- **Streamlit**: Web framework for the frontend
  -**Positive Sentiment**![Positive Sentiment](positive.png)
  -**Negative Sentiment**![Negative Sentiment](negative.png) 
- **FastAPI**: Web framework for the backend API

---

## Contributing
Contributions are welcome! Please fork the repository and create a pull request with your changes.

---

## License
This project is licensed under the MIT License. See the LICENSE file for details.
