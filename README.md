# Automated Real Estate Valuation System

This is a Flask-based web application that predicts real estate values using a machine learning model built with Scikit-learn.

The system is designed for the Nigerian market and displays estimated values in naira.

## What the app does

- Lets users register, log in, and log out
- Accepts property details through a simple web form
- Predicts property value using a trained machine learning model
- Saves each property and prediction record in SQLite
- Shows prediction history for each user

## Project structure

- `run.py` starts the application
- `app/` contains the Flask routes, database models, and ML logic
- `templates/` stores the HTML pages
- `static/` contains the CSS styling

## How to run the app

1. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

2. Start the Flask app:
   ```bash
   python run.py
   ```

3. Open your browser and go to:
   ```text
   http://127.0.0.1:5000
   ```

## Notes

- The first prediction will create the model file automatically inside `instance/`.
- If you want to use real Nigerian property data later, you can replace the synthetic training data in `app/ml.py`.
