# telco-churn-predictor
#requirements.txt is like a grocery shopping list for our project. When you write code on your laptop or Kaggle, libraries like pandas, xgboost, and streamlit are already installed there.But when you upload your code to GitHub and deploy it on Streamlit Cloud, Streamlit runs your app on a brand-new, completely empty computer in the cloud. It doesn't have any of those libraries yet.So before running your app.py, Streamlit Cloud looks for requirements.txt, reads every line inside it, and automatically installs everything on the list: requirements.txt lists all the external Python packages a project needs so anyone—or any cloud server—can automatically install the exact dependencies and run the app without errors.
streamlit      # needed to build the web app
pandas         # needed to read and clean the CSV
numpy          # needed for math behind the scenes
scikit-learn   # needed for Pipeline, scaling, and encoding
xgboost        # needed for the ML model
joblib         # (only needed when loading .pkl files)

