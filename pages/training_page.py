# the following script is intended to prepare the dashboard of complete training 
# lifecycle of catboost model for medical audits binary classifier

import io
import base64
import logging
import pandas as pd
from dash import (
    State,
    Input,
    Output
)

def prepare_features(filepath):
    """
    The following function is used to prepare all the possible
    features of the uploaded dataset.
    NOTE: The following function depends on very specific form of dataset
    """

def select_features(feats_file):
    """
    The following function is used to prepare an algorithm which
    selects best features that are highly correlated with the
    target variable and are not multicollenear.
    Algorithm : Pearson Correlation Matrix
    """

def graphical_analysis(feats_file):
    """
    The following function is used to carry out the graphical
    analysis of the uplaoded dataset afetr preapring features.

    """

def validate_uploaded_dataset(app):
    """
    The following function is used to validate the uploaded 
    dataset by the user for training, validation and testing.
    """
    @app.callback(
        Output("data-table", "data"),
        Output("data-table", "columns"),
        Input("upload-data", "contents"),
        State("upload-data", "filename"),
        prevent_initial_call = True
    )
    def process_file_and_display(contents, filename):

        # write the processing code fo the uploaded file for training
        content_type, content_string = contents.split(",")
        decoded = base64.b64decode(content_string)
        try:
            if not filename.endswith(".csv"):
                logging.error(f"The filename is not a csv file: {filename}")
                return f"Upload a csv file."
            else:
                read_file = pd.read_csv(io.StringIO(decoded.decode("utf-8")))
            if "IsDenied" not in read_file.columns:
                logging.error("IsDenied target varable is not present")
                return "Target variable name must be IsDenied"
            
            data = read_file.to_dict("records")
            columns = [{"name": col, "id": col} for col in read_file.columns]
            read_file.to_csv("./data/train/md_audit_train_new.csv")
            return data, columns
        except Exception as e:
            return f"Error: {e}"


def dataset_feature_engineering(app):
    """
    
    """

    @app.callback(
        Output("output-features", "children"),
        Input("send-btn", "n_clicks")
    )
    def prepare_features():
        file_savepath = pd.read_csv("./data/train/md_audit_train_new.csv")

        data_features = prepare_features(file_savepath)
        best_features = select_features(data_features.get("feats_filepath"))