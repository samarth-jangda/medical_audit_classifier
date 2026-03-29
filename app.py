# The following application is used to prepare the dashboard using Dash-Plotly
# The Dashboard application has three parts : { Model Training Mterics, Feature Engineering and Real-Time Testing }

import dash
from dash import html, dcc, dash_table
from pages.training_page import validate_uploaded_dataset

app = dash.Dash(__name__, use_pages = True)

# --------------------------------------------Add all the Components -----------------------------------------------------
header = html.Div(
    children=[
        # Left Side Panel
        html.H1("Medical Audit Classifier", style={
            "margin": "0",
            "fontSize": "28px"
        }),
        # Right Side Panel
        html.Div([
            dcc.Upload(
                id = "upload-data",
                children = html.Button("Upload Data"),
                multiple = False
            ),
            html.Div(id="output-upload"),
            
            html.Button("Start Training", id = "send-btn", n_clicks = 0),
            
        ],
        
        style = {
            "display" : "flex",
            "gap" : "10px",
            "alignIterm" : "center"      
            })
    ],
    style={
        "width": "100%",
        "padding": "15px 25px",
        "backgroundColor": "#1f2c56",
        "color": "white",
        "display": "flex",
        "justifyContent": "space-between",  # 👈 pushes left & right apart
        "alignItems": "center",
        "boxShadow": "0px 2px 5px rgba(0,0,0,0.2)"
    },
    
)

component_2 = dash_table.DataTable(
    id="data-table",
    page_size=10,

    style_table={
        "overflowX": "auto",
        "backgroundColor": "#0e1117"
    },

    style_header={
        "backgroundColor": "#56551f",
        "color": "white",
        "fontWeight": "bold"
    },

    style_cell={
        "backgroundColor": "#0e1117",
        "color": "white",
        "textAlign": "left",
        "padding": "8px"
    }
)

# ---------------------------------------------Call all the Components ---------------------------------------------------
app.layout = html.Div([
    header,
    component_2,
    dcc.Loading(
        id = "loading-popup",
        type = "circle"
    ),

    dash.page_container,
    
], style={
    "backgroundColor": "#0e1117",
    "minHeight": "100vh",
    "color": "white"
})
validate_uploaded_dataset(app)


if __name__ == "__main__":
    app.run(debug = True)