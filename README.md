# Bengaluru Urban Livability Index

**Live dashboard:** https://bengaluru-urban-livability-indexgit-c2htjvekmyrpfngyxu2efx.streamlit.app/

A Streamlit dashboard and companion notebook for exploring a synthetic livability index across ten Bengaluru neighborhoods.

The project compares neighborhoods across five civic dimensions:

- Air quality
- Green cover
- Healthcare access
- Public transit
- Congestion

Each indicator is normalized to a 0-10 score, combined into a weighted livability score, ranked, clustered with K-Means, and visualized through charts and an interactive Folium map.

## Features

- Interactive Streamlit dashboard
- Adjustable weights for each livability dimension
- Neighborhood ranking and tiering
- Normalized score heatmap
- Radar comparison for selected neighborhoods
- K-Means clustering with PCA visualization
- Interactive Folium map with neighborhood markers
- Raw and normalized data tables
- Notebook version of the analysis workflow

## Project Structure

```text
Bengaluru Urban Livability Index/
|-- app.py
|-- README.md
|-- requirements.txt
`-- notebooks/
    `-- Bengaluru_Urban_Livability_Index.ipynb
```

## Setup

From the project folder, create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit in your browser.

## Run the Notebook

Start Jupyter from the project folder:

```bash
jupyter notebook
```

Open:

```text
notebooks/Bengaluru_Urban_Livability_Index.ipynb
```

## Data Note

The dataset is synthetic and intended for analysis practice, presentation, and dashboard prototyping. The values are plausible examples, not official civic measurements.

## Tech Stack

- Python
- Streamlit
- Pandas and NumPy
- Plotly
- Folium
- scikit-learn
- Jupyter
