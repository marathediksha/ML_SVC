import math
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)

PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Loan eligibility check</title>
  <style>
:root{color-scheme:light dark;--bg:#eef2f5;--panel:#fff;--ink:#16263a;--line:#c5d0da;--accent:#1d5c8f;--yes:#19734a;--no:#a8362f}
@media (prefers-color-scheme:dark){:root{--bg:#0f1822;--panel:#182534;--ink:#e6edf3;--line:#34475b;--accent:#3d86c2;--yes:#5fcf99;--no:#ff8a80}}
*{box-sizing:border-box}
body{margin:0 auto;max-width:62rem;padding:2rem 1rem;background:var(--bg);color:var(--ink);font:1rem/1.5 "Segoe UI",system-ui,sans-serif}
header{border-bottom:3px solid var(--accent);margin-bottom:1.5rem}
h1{margin:0;font-size:2rem}
main{display:grid;grid-template-columns:1fr 17rem;gap:1.5rem;align-items:start}
form,aside{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:1.5rem}
fieldset{display:grid;grid-template-columns:repeat(auto-fit,minmax(13rem,1fr));gap:1rem;border:0;padding:0;margin:0 0 1.5rem}
legend{font-size:1.15rem;font-weight:600;margin-bottom:.75rem}
label{display:flex;flex-direction:column;justify-content:space-between;gap:.25rem;font-size:.9rem}
input,select{width:100%;padding:.55rem;font:inherit;color:inherit;background:var(--panel);border:1px solid var(--line);border-radius:4px}
button{width:100%;padding:.75rem;font:600 1rem inherit;font-family:inherit;color:#fff;background:var(--accent);border:0;border-radius:4px;cursor:pointer}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px}
aside{position:sticky;top:1rem}
aside h2{margin-top:0}
.yes{color:var(--yes)}.no{color:var(--no)}
@media (max-width:46rem){main{grid-template-columns:1fr}aside{position:static}}
  </style>
</head>
<body>
{% macro select(name, label, options) %}
  <label>{{ label }}
    <select name="{{ name }}" required>
      <option value="">Choose</option>
      {% for o in options %}<option {% if form.get(name) == o %}selected{% endif %}>{{ o }}</option>{% endfor %}
    </select>
  </label>
{% endmacro %}
{% macro number(name, label, default='') %}
  <label>{{ label }}
    <input type="number" name="{{ name }}" min="0" step="any" required value="{{ form.get(name, default) }}">
  </label>
{% endmacro %}

<header>
  <h1>Loan eligibility check</h1>
  <p>Enter the applicant’s details to see what the model predicts.</p>
</header>

<main>
  <form method="post" action="/">
    <fieldset>
      <legend>Applicant</legend>
      {{ select('Gender', 'Gender', choices['Gender']) }}
      {{ select('Married', 'Married', choices['Married']) }}
      {{ select('Dependents', 'Dependents', choices['Dependents']) }}
      {{ select('Education', 'Education', choices['Education']) }}
      {{ select('Self_Employed', 'Self-employed', choices['Self_Employed']) }}
    </fieldset>
    <fieldset>
      <legend>Income and loan</legend>
      {{ number('ApplicantIncome', 'Applicant monthly income') }}
      {{ number('CoapplicantIncome', 'Co-applicant monthly income', 0) }}
      {{ number('LoanAmount', 'Loan amount (in thousands)') }}
      {{ number('Loan_Amount_Term', 'Loan term (months)', 360) }}
      {{ select('Credit_History', 'Credit history', choices['Credit_History']) }}
      {{ select('Property_Area', 'Property area', areas) }}
    </fieldset>
    <button type="submit">Check eligibility</button>
  </form>

  <aside aria-live="polite">
    {% if error %}
      <h2>Check your entries</h2><p>{{ error }}</p>
    {% elif result == 'Y' %}
      <h2 class="yes">Likely approved</h2><p>The model predicts this loan would be approved.</p>
    {% elif result == 'N' %}
      <h2 class="no">Likely rejected</h2><p>The model predicts this loan would be rejected.</p>
    {% else %}
      <h2>Result</h2><p>Your prediction will appear here.</p>
    {% endif %}
    <small>A model estimate, not a lending decision.</small>
  </aside>
</main>
</body>
</html>
'''

with open(Path(__file__).parent / "svc_model.pkl", "rb") as f:
    model = pickle.load(f)

# Same encoding as the notebook (LabelEncoder sorts labels alphabetically)
CHOICES = {
    "Gender": {"Female": 0, "Male": 1},
    "Married": {"No": 0, "Yes": 1},
    "Dependents": {"0": 0, "1": 1, "2": 2, "3+": 3},
    "Education": {"Graduate": 0, "Not Graduate": 1},
    "Self_Employed": {"No": 0, "Yes": 1},
    "Credit_History": {"Meets guidelines": 1, "Does not meet guidelines": 0},
}
NUMBERS = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
AREAS = ["Rural", "Semiurban", "Urban"]


def build_row(form):
    row = {name: options[form[name]] for name, options in CHOICES.items()}
    for name in NUMBERS:
        value = float(form[name])
        if not math.isfinite(value) or value < 0:
            raise ValueError(name)
        row[name] = value
    if form["Property_Area"] not in AREAS:
        raise ValueError("Property_Area")
    for area in AREAS:
        row[f"Property_Area_{area}"] = int(form["Property_Area"] == area)
    # Column order must match training
    return pd.DataFrame([row])[list(model.feature_names_in_)]


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    if request.method == "POST":
        try:
            result = model.predict(build_row(request.form))[0]
        except (KeyError, ValueError):
            error = "Fill in every field. Amounts must be 0 or more."
    return render_template_string(PAGE, result=result, error=error,
                           form=request.form, choices=CHOICES, areas=AREAS)


if __name__ == "__main__":
    app.run(debug=False)
