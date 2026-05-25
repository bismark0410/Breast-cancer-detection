from flask import Flask, request, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the saved model
with open('cancer_model.pkl', 'rb') as file:
    model = pickle.load(file)

# List of the 30 features your model expects (based on your dataset)
FEATURE_NAMES = [
    'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean', 
    'compactness_mean', 'concavity_mean', 'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean', 
    'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se', 
    'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 'fractal_dimension_se', 
    'radius_worst', 'texture_worst', 'perimeter_worst', 'area_worst', 'smoothness_worst', 
    'compactness_worst', 'concavity_worst', 'concave points_worst', 'symmetry_worst', 'fractal_dimension_worst'
]

@app.route('/')
def home():
    # Pass the feature names to the HTML template to dynamically generate input fields
    return render_template('index.html', features=FEATURE_NAMES)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract values from the form and convert them to floats
        float_features = [float(request.form[feature]) for feature in FEATURE_NAMES]
        
        # Convert to numpy array and reshape for prediction
        final_features = [np.array(float_features)]
        
        # Make the prediction
        prediction = model.predict(final_features)
        
        # Determine the result text based on your cleaning logic ('M': 1, 'B': 0)
        if prediction[0] == 1:
            output = 'Malignant (Cancerous)'
            color = 'red'
        else:
            output = 'Benign (Non-Cancerous)'
            color = 'green'
            
        return render_template('index.html', features=FEATURE_NAMES, prediction_text=f'Predicted Diagnosis: {output}', color=color)
    
    except Exception as e:
        return render_template('index.html', features=FEATURE_NAMES, prediction_text=f'Error in processing: Make sure all 30 fields are filled with numbers.', color='red')

if __name__ == "__main__":
    app.run(debug=True)