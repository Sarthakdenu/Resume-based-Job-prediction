from flask import Flask, request, render_template
import pickle
import numpy as np

MODEL_PATH = 'clf.pkl'  # Update with your model's file name
VECTORIZER_PATH = 'tfidf.pkl'  # Update with your vectorizer's file name
with open(MODEL_PATH, 'rb') as f:
    model = pickle.load(f)
with open(VECTORIZER_PATH, 'rb') as f:
    vectorizer = pickle.load(f)

CATEGORY_MAPPING = {
    15: "Java Developer",
    23: "Testing",
    8: "DevOps Engineer",
    20: "Python Developer",
    24: "Web Designing",
    12: "HR",
    13: "Hadoop",
    3: "Blockchain",
    10: "ETL Developer",
    18: "Operations Manager",
    6: "Data Science",
    22: "Sales",
    16: "Mechanical Engineer",
    1: "Arts",
    7: "Database",
    11: "Electrical Engineering",
    14: "Health and fitness",
    19: "PMO",
    4: "Business Analyst",
    9: "DotNet Developer",
    2: "Automation Testing",
    17: "Network Security Engineer",
    21: "SAP Developer",
    5: "Civil Engineer",
    0: "Advocate",
}

# Create the Flask app
app = Flask(__name__)


# Define the home route
@app.route('/')
def index():
    return '''
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Report Scanner</title>
        <style>
            body {
                font-family: Arial, sans-serif;
                background-color: #f4f4f9;
                margin: 0;
                padding: 0;
                display: flex;
                justify-content: center;
                align-items: center;
                height: 100vh;
            }
            .container {
                background: #ffffff;
                padding: 20px;
                border-radius: 8px;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                width: 500px;
                text-align: center;
            }
            h1 {
                color: #333;
            }
            textarea {
                width: 100%;
                height: 150px;
                border: 1px solid #ddd;
                border-radius: 4px;
                padding: 10px;
                font-size: 16px;
                margin-bottom: 20px;
            }
            button {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 10px 20px;
                font-size: 16px;
                border-radius: 4px;
                cursor: pointer;
                transition: background-color 0.3s;
            }
            button:hover {
                background-color: #45a049;
            }
            footer {
                margin-top: 20px;
                font-size: 12px;
                color: #777;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>Paste Your Report Text</h1>
            <form action="/predict" method="post">
                <textarea name="resume_text" placeholder="Paste your resume text here..." required></textarea><br>
                <button type="submit">Submit</button>
            </form>
            <footer>&copy; 2024 Report Scanner</footer>
        </div>
    </body>
    </html>
    '''

# Define the route to handle text input and make predictions
@app.route('/predict', methods=['POST'])
def predict():
    resume_text = request.form.get('resume_text')
    if not resume_text:
        return "No resume text provided", 400

    # Vectorize the input text using the loaded vectorizer
    resume_text_vectorized = vectorizer.transform([resume_text])

    # Make prediction
    predicted_id = model.predict(resume_text_vectorized)[0]
    predicted_category = CATEGORY_MAPPING.get(predicted_id, "Unknown Category")

    return f'''
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Prediction Result</title>
            <style>
                body {{
                    font-family: Arial, sans-serif;
                    background-color: #f4f4f9;
                    margin: 0;
                    padding: 0;
                    display: flex;
                    justify-content: center;
                    align-items: center;
                    height: 100vh;
                }}
                .container {{
                    background: #ffffff;
                    padding: 20px;
                    border-radius: 8px;
                    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                    width: 500px;
                    text-align: center;
                }}
                h1 {{
                    color: #333;
                }}
                p {{
                    font-size: 18px;
                    color: #555;
                }}
                a {{
                    color: #4CAF50;
                    text-decoration: none;
                    font-size: 16px;
                    margin-top: 20px;
                    display: inline-block;
                }}
                a:hover {{
                    text-decoration: underline;
                }}
                footer {{
                    margin-top: 20px;
                    font-size: 12px;
                    color: #777;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <h1>Prediction Result</h1>
                <p>Your report is classified as: <strong>{predicted_category}</strong></p>
                <a href="/">Go back</a>
                <footer>&copy; 2024 Resume Scanner</footer>
            </div>
        </body>
        </html>
    '''

if __name__ == '__main__':
    app.run(debug=True)
