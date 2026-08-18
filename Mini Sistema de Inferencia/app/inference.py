import joblib
import pandas as pd

model_path = "models/bank_marketing_pipeline.joblib"

pipeline = joblib.load(model_path)

def predict_client(data: dict) -> dict:
    df = pd.DataFrame([data])
    
    prob = pipeline.predict_proba(df)[0,1]
    prediction = "yes" if prob >= 0.5 else "no"
    
    if prob >= 0.5:
        classification = "potencialmente interesado"
    else:
        classification = "poco probable"
    
    return{
        "prediction": prediction,
        "probability": round(float(prob), 4),
        "classification": classification
    }