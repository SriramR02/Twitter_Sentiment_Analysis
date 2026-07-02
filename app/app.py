import streamlit as st
import pandas as pd
import joblib
from preprocess_text import preprocess_text
from tweetclaw_import import load_tweetclaw_rows

# Set page configuration
st.set_page_config(page_title='Twitter Sentiment Analysis', layout='wide')

# Load the preprocessed data
@st.cache_data
def load_data():
    return pd.read_csv('processed_twitter_data.csv')

# Load the model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load('trained_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

# Load data and model
twitter_data = load_data()
model, vectorizer = load_model()

# Streamlit app
# Sidebar for navigation
with st.sidebar:
    selected = st.selectbox("Main Menu", ["Home", "Analyze Tweet", "Batch Upload", "About"])

# Home tab
if selected == "Home":
    st.title('Welcome to Twitter Sentiment Analysis')
    st.write('This app predicts the sentiment of a given tweet using a machine learning model.')

# Analyze Tweet tab
if selected == "Analyze Tweet":
    st.title('Analyze Tweet Sentiment')
    user_input = st.text_area('Enter a tweet:', '')

    if st.button('Analyze'):
        if user_input:
            # Preprocess the input text
            processed_text = preprocess_text(user_input)
            # Vectorize the processed text
            vectorized_text = vectorizer.transform([processed_text])
            # Predict the sentiment
            prediction = model.predict(vectorized_text)
            sentiment = 'Positive' if prediction[0] == 4 else 'Negative'
            st.write(f'Sentiment: {sentiment}')
        else:
            st.write('Please enter a tweet to analyze.')

# Batch Upload tab
if selected == "Batch Upload":
    st.title('Analyze TweetClaw Export')
    uploaded_file = st.file_uploader(
        'Upload a TweetClaw JSON, JSONL, NDJSON, or CSV export:',
        type=['json', 'jsonl', 'ndjson', 'csv'],
    )

    if uploaded_file is not None:
        tweets = load_tweetclaw_rows(uploaded_file)

        if tweets.empty:
            st.warning('No tweet text found in the uploaded file.')
        else:
            processed_text = tweets['text'].apply(preprocess_text)
            vectorized_text = vectorizer.transform(processed_text)
            predictions = model.predict(vectorized_text)
            tweets['sentiment'] = [
                'Positive' if prediction == 4 else 'Negative'
                for prediction in predictions
            ]

            st.write(tweets['sentiment'].value_counts())
            st.dataframe(tweets)
            st.download_button(
                'Download analyzed CSV',
                tweets.to_csv(index=False),
                file_name='tweetclaw_sentiment_results.csv',
                mime='text/csv',
            )

# About tab
if selected == "About":
    st.title('About')
    st.write('This app was developed to demonstrate sentiment analysis on tweets using a machine learning model. It uses logistic regression to classify tweets as positive or negative.')
