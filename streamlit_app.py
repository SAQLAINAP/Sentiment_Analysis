import streamlit as st
import requests

API_URL = "http://127.0.0.1:5000/api/predict"

def main():
    st.title("Sentiment Analysis Demo with Streamlit")
    st.write("Enter text to analyze its sentiment:")

    user_input = st.text_area("Input Text", "")

    if st.button("Predict"):
        if user_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            try:
                response = requests.post(API_URL, json={"text": user_input})
                if response.status_code == 200:
                    prediction = response.json().get("prediction")
                    # Invert label interpretation: 0 = Positive, 1 = Negative
                    sentiment = "Positive" if prediction == 0 else "Negative"
                    st.success(f"Prediction: {sentiment}")
                else:
                    st.error(f"API error: {response.json().get('error', 'Unknown error')}")
            except Exception as e:
                st.error(f"Request failed: {str(e)}")

if __name__ == "__main__":
    main()
