# Bengaluru Urban Livability Index

A compact Jupyter Notebook project that builds a synthetic livability index for ten Bengaluru neighborhoods using five civic dimensions:

- Air Quality
- Green Cover
- Healthcare Access
- Public Transit
- Congestion

The notebook covers data creation, cleaning, normalization, composite scoring, exploratory charts, K-Means clustering, an interactive Folium map, weight sensitivity analysis, and generated civic recommendations.

## Project layout

```text
Bengaluru Urban Livability Index/
├── notebooks/
│   └── Bengaluru_Urban_Livability_Index.ipynb
├── README.md
└── requirements.txt
```

## Notes

The data is synthetic and meant for analysis practice, presentation, and dashboard prototyping. Values are chosen to be plausible, not authoritative.

## Streamlit dashboard

Run the dashboard from the project folder:

```bash
streamlit run app.py
```

The dashboard keeps the notebook's main workflow but makes the weights, rankings, radar comparison, clustering view, and map interactive.
