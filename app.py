

import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
import pandas as pd
import numpy as np
import joblib
import json
import shap
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

# Load model and scaler
try:
    model = joblib.load("ensemble_model.pkl")
    scaler = joblib.load("scaler.pkl")

    with open("selected_features.json", "r") as f:
        selected_features = json.load(f)

    print("Model, Scaler, and Features loaded successfully.")
except Exception as e:
    messagebox.showerror("Error", f"Error loading model files: {e}")
    raise SystemExit


# Mapping
flag_options = ["SF", "S0", "REJ", "RSTR", "RSTO", "SH", "OTH"]
flag_mapping = {
    "OTH": 0,
    "REJ": 1,
    "RSTR": 2,
    "RSTO": 3,
    "S0": 4,
    "SF": 5,
    "SH": 6
}

uploaded_csv_path = None
csv_results_df = None



def generate_simple_explanation(prediction, shap_values, features):

    # Get absolute values for ranking
    abs_vals = np.abs(shap_values)

    top_idx = abs_vals.argsort()[::-1][:3]

    top_features = []
    for i in top_idx:
        top_features.append(f"{features[i]} increased likelihood of {prediction}")

    return "; ".join(top_features)


# MANUAL INPUT PREDICTION 
def predict_from_input():
    try:
        input_data = []

        for entry in entry_fields:
            if isinstance(entry, tk.StringVar):
                value = flag_mapping.get(entry.get(), 0)
            else:
                val = entry.get().strip()
                if val == "":
                    messagebox.showwarning("Missing Input", "Please fill all fields.")
                    return
                value = float(val)
            input_data.append(value)

        input_df = pd.DataFrame([input_data], columns=selected_features)
        X_scaled = scaler.transform(input_df)

        pred_label = model.predict(X_scaled)[0]
        prediction = "Attack" if pred_label == 1 else "Normal"

        # SHAP
        explainer = shap.Explainer(model.predict_proba, pd.DataFrame(X_scaled, columns=selected_features))
        shap_values = explainer(pd.DataFrame(X_scaled, columns=selected_features))
        shap_vals = shap_values.values[0, :, 1]

        #Use simple explanation logic
        explanation = generate_simple_explanation(prediction, shap_vals, selected_features)

        result_text.set(f"Prediction: {prediction}\n\nTop contributing features:\n{explanation}")

    except Exception as e:
        messagebox.showerror("Error", f"Prediction failed: {e}")


# CSV UPLOAD 
def upload_csv():
    global uploaded_csv_path
    uploaded_csv_path = filedialog.askopenfilename(filetypes=[("CSV Files", "*.csv")])

    if uploaded_csv_path:
        file_name = uploaded_csv_path.split("/")[-1]  
        
        csv_file_label.config(text=file_name)
        csv_result_display.pack_forget()
        save_csv_button.grid_remove()

        messagebox.showinfo(
            "File Uploaded",
            f"File \"{file_name}\" successfully uploaded!"
        )


#  CSV PREDICTION 
def predict_from_csv():
    global csv_results_df

    if not uploaded_csv_path:
        messagebox.showwarning("No File", "Upload a CSV file first.")
        return

    try:
        df = pd.read_csv(uploaded_csv_path)

        # Ensure required features exist
        for col in selected_features:
            if col not in df.columns:
                messagebox.showerror("Error", f"Missing column: {col}")
                return

        # Encode flag if present
        if "flag" in df.columns:
            df["flag"] = df["flag"].map(flag_mapping).fillna(0).astype(int)

        X_scaled = scaler.transform(df[selected_features])
        preds = model.predict(X_scaled)
        df["Prediction"] = ["Attack" if p == 1 else "Normal" for p in preds]

        # SHAP for batch
        explainer = shap.Explainer(model.predict_proba, pd.DataFrame(X_scaled, columns=selected_features))
        shap_values = explainer(pd.DataFrame(X_scaled, columns=selected_features))
        shap_vals = shap_values.values[:, :, 1]

        explanations = []
        for i in range(len(df)):
            explanation = generate_simple_explanation(
                df["Prediction"][i],
                shap_vals[i],
                selected_features
            )
            explanations.append(explanation)

        df["Top_Factors"] = explanations
        csv_results_df = df.copy()

        # Show first 10 lines
        csv_result_display.config(state="normal")
        csv_result_display.delete(1.0, tk.END)

        for i in range(min(10, len(df))):
            csv_result_display.insert(
                tk.END,
                f"Row {i+1}: {df['Prediction'][i]} | {df['Top_Factors'][i]}\n"
            )

        csv_result_display.config(state="disabled")
        csv_result_display.pack()
        save_csv_button.grid()

    except Exception as e:
        messagebox.showerror("Error", f"CSV prediction failed: {e}")


# SAVE CSV
def save_csv_results():
    global csv_results_df
    if csv_results_df is None:
        messagebox.showwarning("No Results", "No prediction results to save.")
        return

    save_path = filedialog.asksaveasfilename(
        defaultextension=".csv",
        filetypes=[("CSV files", "*.csv")],
        title="Save Predictions CSV"
    )

    if save_path:
        try:
            csv_results_df.to_csv(save_path, index=False)
            messagebox.showinfo("Saved", f"Results saved:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Save failed:\n{e}")


#  RESET 
def reset_manual_inputs():
    for entry in entry_fields:
        if isinstance(entry, tk.StringVar):
            entry.set(flag_options[0])
        else:
            entry.delete(0, tk.END)
    result_text.set("")


def reset_csv_section():
    global uploaded_csv_path, csv_results_df
    uploaded_csv_path = None
    csv_results_df = None
    csv_file_label.config(text="No file uploaded.")
    csv_result_display.pack_forget()
    save_csv_button.grid_remove()


# GUI 
root = tk.Tk()
root.title("Intrusion Detection System Using Ensemble Learning")
root.geometry("850x900")
root.config(bg="#1e1e1e")

# Title
title_label = tk.Label(
    root,
    text="Intrusion Detection System Using Ensemble Learning",
    bg="#1e1e1e",
    fg="white",
    font=("Segoe UI", 18, "bold")
)
title_label.pack(pady=15)


#  Manual Input Section 
manual_frame = tk.LabelFrame(root, text="Single Instance Prediction",
                             fg="white", bg="#1e1e1e", font=("Segoe UI", 12, "bold"),
                             labelanchor="n", padx=10, pady=10)
manual_frame.pack(padx=20, pady=10, fill="x", anchor="center")

entry_fields = []
for feat in selected_features:
    lbl = tk.Label(manual_frame, text=feat, bg="#1e1e1e", fg="white", font=("Segoe UI", 10))
    lbl.pack(anchor = "center", pady = 2)

    if feat == "flag":
        var = tk.StringVar()
        var.set(flag_options[0])
        dropdown = tk.OptionMenu(manual_frame, var, *flag_options)
        dropdown.config(width=25, bg ="#2e2e2e", fg = "white", highlightthickness=0)
        dropdown.pack(pady=2, anchor="center")
        entry_fields.append(var)
    else:
        entry = tk.Entry(manual_frame, width=30)
        entry.pack(pady=2, anchor="center")
        entry_fields.append(entry)

manual_btn_frame = tk.Frame(manual_frame, bg="#1e1e1e")
manual_btn_frame.pack(pady=10)

tk.Button(manual_btn_frame, text="Predict", command=predict_from_input,
          bg="#2e8b57", fg="white", width=15).grid(row=0, column=0, padx=10)

tk.Button(manual_btn_frame, text="Reset", command=reset_manual_inputs,
          bg="#B22222", fg="white", width=15).grid(row=0, column=1, padx=10)

result_text = tk.StringVar()
result_label = tk.Label(root, textvariable=result_text, bg="#1e1e1e",
                        fg="#FFD700", font=("Consolas", 12), wraplength=750)
result_label.pack(pady=10)


# CSV Section 
csv_frame = tk.LabelFrame(root, text="Batch Prediction from CSV File", fg="white",
                          bg="#1e1e1e", font=("Segoe UI", 12, "bold"),
                          labelanchor="n", padx=10, pady=10)
csv_frame.pack(padx=20, pady=10, fill="x", anchor="center")

csv_upload_btn = tk.Button(csv_frame, text="Upload CSV File", command=upload_csv,
                           bg="#4682B4", fg="white", width=20)
csv_upload_btn.pack(side="left", padx=10)

csv_file_label = tk.Label(
    csv_frame,
    text="No file uploaded.",
    bg="#D8C7C7",
    fg="black",
    width=50,
    anchor="w",      
    justify="left"   
)

csv_file_label.pack(side="left", padx=10)

csv_btn_frame = tk.Frame(root, bg="#1e1e1e")
csv_btn_frame.pack(pady=10)

tk.Button(csv_btn_frame, text="Predict CSV", command=predict_from_csv,
          bg="#DAA520", fg="white", width=20).grid(row=0, column=0, padx=10)

tk.Button(csv_btn_frame, text="Reset CSV", command=reset_csv_section,
          bg="#B22222", fg="white", width=20).grid(row=0, column=1, padx=10)

save_csv_button = tk.Button(csv_btn_frame, text="Save CSV Results", command=save_csv_results,
                            bg="#3CB371", fg="white", width=20)
save_csv_button.grid(row=0, column=2, padx=10)
save_csv_button.grid_remove()

csv_output_frame = tk.Frame(root, bg="#1e1e1e")
csv_output_frame.pack(pady=15)   

csv_result_display = scrolledtext.ScrolledText(
    csv_output_frame,
    width=100,
    height=15,
    wrap=tk.WORD,
    bg="#2e2e2e",
    fg="white"
)
csv_result_display.pack(pady=10)  
csv_result_display.pack_forget()

csv_result_display.pack_forget()

print("App running...")
root.mainloop()
