import gradio as gr
import pandas as pd
import pickle

# Load the model
with open("model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

def predict_water(ph, Hardness, Solids, Chloramines, Sulfate, Conductivity,
                  Organic_carbon, Trihalomethanes, Turbidity):

    hardness_solids_ratio = Hardness / (Solids + 1)

    df = pd.DataFrame([{
        "ph": ph,
        "Hardness": Hardness,
        "Solids": Solids,
        "Chloramines": Chloramines,
        "Sulfate": Sulfate,
        "Conductivity": Conductivity,
        "Organic_carbon": Organic_carbon,
        "Trihalomethanes": Trihalomethanes,
        "Turbidity": Turbidity,
        "Hardness_Solids_Ratio": hardness_solids_ratio
    }])

    prediction = loaded_model.predict(df)[0]
    label = "Safe to Drink" if prediction == 1 else "Unsafe"

    return label

# UI
inputs = [
    gr.Number(label="pH"),
    gr.Number(label="Hardness"),
    gr.Number(label="Solids"),
    gr.Number(label="Chloramines"),
    gr.Number(label="Sulfate"),
    gr.Number(label="Conductivity"),
    gr.Number(label="Organic Carbon"),
    gr.Number(label="Trihalomethanes"),
    gr.Number(label="Turbidity"),
]

app = gr.Interface(
    fn=predict_water,
    inputs=inputs,
    outputs="text",
    title="Water Classifier (Binary)"
)

app.launch()