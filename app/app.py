import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from preprocess_text import preprocess_text
from xquik_export import normalize_xquik_rows

# Set page configuration
st.set_page_config(page_title='Twitter Sentiment Analysis', layout='wide')

# Load the preprocessed data
@st.cache_data
def load_data():
    path = Path('processed_twitter_data.csv')
    if not path.exists():
        return pd.DataFrame(columns=['target', 'id', 'date', 'flag', 'user', 'text'])
    return pd.read_csv(path)

# Load the model and vectorizer
@st.cache_resource
def load_model():
    model_path = Path('trained_model.pkl')
    vectorizer_path = Path('vectorizer.pkl')
    if not model_path.exists() or not vectorizer_path.exists():
        return None, None
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

# Load data and model
twitter_data = load_data()
model, vectorizer = load_model()

# Streamlit app
# Sidebar for navigation
with st.sidebar:
    selected = st.selectbox("Main Menu", ["Home", "Analyze Tweet", "About"])

# Home tab
if selected == "Home":
    st.title('Welcome to Twitter Sentiment Analysis')
    st.write('This app predicts the sentiment of a given tweet using a machine learning model.')
    if twitter_data.empty:
        st.info('No processed dataset found yet. Run the preprocessing pipeline to populate the dashboard data.')

# Analyze Tweet tab
if selected == "Analyze Tweet":
    st.title('Analyze Tweet Sentiment')
    user_input = st.text_area('Enter a tweet:', '')
    xquik_upload = st.file_uploader(
        'Upload a Xquik tweet CSV export',
        type=['csv'],
        help='Uses tweet_text, full_text, text, content, or body as the text column.'
    )

    if xquik_upload is not None:
        try:
            xquik_rows = normalize_xquik_rows(pd.read_csv(xquik_upload).to_dict('records'))
            if xquik_rows:
                st.dataframe(pd.DataFrame(xquik_rows).head(10), use_container_width=True)
                if not user_input:
                    user_input = xquik_rows[0]['text']
            else:
                st.warning('No usable text rows were found in the Xquik export.')
        except Exception as error:
            st.error(f'Could not read Xquik export: {error}')

    if st.button('Analyze'):
        if model is None or vectorizer is None:
            st.warning('Model files are missing. Run training first to create trained_model.pkl and vectorizer.pkl.')
        elif user_input:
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

# About tab
if selected == "About":
    st.title('About')
    st.write('This app was developed to demonstrate sentiment analysis on tweets using a machine learning model. It uses logistic regression to classify tweets as positive or negative.')
