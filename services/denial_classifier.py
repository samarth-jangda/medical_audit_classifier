# The following script is used to train a catboost model
# 1) Load the corresponding dataset using the provided file.
# 2) Find the categorical features 
# 3) Prepare a training class which will load the model, load the parameters and train the model

import numpy as np
import pandas as pd
import os, stat, argparse
import pickle,json,logging
import matplotlib.pyplot as plt
from dataclasses import dataclass
from prepare_feats import features
from sklearn.metrics import confusion_matrix
from catboost import Pool, CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, log_loss
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, f1_score

parser = argparse.ArgumentParser(
        description = "The following file is used to prepare the features",
        epilog = "",
        formatter_class = argparse.ArgumentDefaultsHelpFormatter
    )

parser.add_argument("--datafile-path", type = str, default = "", required = True,
                    help = "")

parser.add_argument("--features-json", type = str, default = "", required = True,
                    help = "")

parser.add_argument("--output-model-path", type = str, default = "", required = True,
                    help = "")

# args = parser.parse_args()

# script parameters
dataset_file = "data/train/md_audit_train.csv"
model_parameters = "data/model_config.json"
output_model_path = "data/models"

# ------------------------------------- PREPARING DATASET ---------------------------------------



@dataclass
class DataclassConfig:
    file_path: str
    target_variable: str
    test_size: float = 0.2
    random_state: int = 42
    
@dataclass
class DatasetLoader:
    config: DataclassConfig
    
    def load_dataset(self) -> pd.DataFrame:
        
        dataframe = pd.read_csv(self.config.file_path)
        dataframe = features(dataframe)
        
        # handle categorical NaN
        categorical_features = dataframe.select_dtypes(include=["object", "category"]).columns
        dataframe[categorical_features] = (
            dataframe[categorical_features]
            .fillna("missing")
            .astype(str)
        )
        return dataframe
    
    def split_dataset(self):
        dataframe = self.load_dataset()
        if "ClaimStatus" in dataframe.columns:
            dataframe.drop(columns = ["ClaimStatus"])
        features_to_use = [
            'CompositeFacilityCode','ServiceDurationDays','ChargePerUnit', 'Log_TotalChargeAmt', 'Log_ClaimSubmissionDelay',
            'ProcedureCode', 'AgeCategory', 'TaxonomyLabel', 'ClaimFilingIndCd',
            'LineSizeCategory', 'Age_Charge_Interaction', 'ChargePerDay', 'UnitsPerDay'
        ]    
        X = dataframe[features_to_use] # fetching all the independent features from the dataset
        y = dataframe[self.config.target_variable] # fetching the targte variable from the dataset
        
        # preparing the required test and train dataset
        X_train, X_test, y_train , y_test = train_test_split(
            X,
            y,
            test_size = self.config.test_size,
            random_state = self.config.random_state
        )
        # Attach target to training set
        # train_df = X_train.copy()
        # train_df['IsDenied'] = y_train

        # # Compute encoding
        # procedure_denial_map = train_df.groupby('ProcedureCode')['IsDenied'].mean()

        # # Map to datasets
        # X_train['Procedure_Denial_Rate'] = X_train['ProcedureCode'].map(procedure_denial_map)
        # X_test['Procedure_Denial_Rate'] = X_test['ProcedureCode'].map(procedure_denial_map)

        # # Handle unseen procedures
        # global_mean = y_train.mean()
        # X_test['Procedure_Denial_Rate'] = X_test['Procedure_Denial_Rate'].fillna(global_mean)
        
        return X_train, X_test, y_train , y_test
    
    def get_categorical_indices(self, X):
        categorical_features = X.select_dtypes(include=["object", "category"]).columns
        return [X.columns.get_loc(col) for col in categorical_features]
    
    def get_data_pooling(self):
        X_train, X_test, y_train , y_test = self.split_dataset()
        
        categorical_indices = self.get_categorical_indices(X_train)
        
        training_pool = Pool(
            data = X_train,
            label = y_train,
            cat_features = categorical_indices
        )
        
        testing_pool = Pool(
            data = X_test,
            label = y_test,
            cat_features = categorical_indices
        )
        
        return training_pool, testing_pool, y_test

# -------------------------------------CATBOOST MODEL TRAINING ------------------------------------------- 

def plot_training_validation_curve(evaluation_results, out_model_path):
    """
    
    """
    train_loss = evaluation_results['learn']['Logloss']
    val_loss = evaluation_results['validation']['Logloss']

    plt.figure(figsize=(8,5))

    plt.plot(train_loss, label="Train")
    plt.plot(val_loss, label="Validation")

    plt.xlabel("Iterations")
    plt.ylabel("LogLoss")
    plt.title("Training vs Validation Curve")
    plt.legend()

    plt.savefig(f"{out_model_path}/learning_curve.png")
    plt.show()


class CatBoostDenialClassifier:
    def __init__(self, train_data, test_data, y_test, model_params, model_save_path):
        self.train_dataset = train_data
        self.test_dataset = test_data
        self.model_parameters = model_params
        self.model_output_path = model_save_path
        self.y_test_data = y_test
    
    def train_model(self):
        """
        The following function will load the model
        with all the dataset and parameters and start the model
        training.
        1) Initiaalize the model.
        2) Load the parameters
        3) Start with model training.
        """
        model = CatBoostClassifier(
            iterations = self.model_parameters.get("iterations"),
            depth = self.model_parameters.get("depth"),
            learning_rate = self.model_parameters.get("l_rate"),
            loss_function = self.model_parameters.get("loss_function"),
            verbose = self.model_parameters.get("model_verbose"),
            l2_leaf_reg = self.model_parameters.get("l2_leaf_reg"),
            random_strength = self.model_parameters.get("random_strength"),
            class_weights = self.model_parameters.get("class_weights"),
            bagging_temperature = self.model_parameters.get("bagging_temperature")
        )
        model.fit(
            self.train_dataset,
            eval_set = self.test_dataset
        )
        training_results = model.get_evals_result()
        validation_curve = plot_training_validation_curve(training_results, self.model_output_path)
        with open(f"{self.model_output_path}/catboost_model.pkl", "wb") as f:
            pickle.dump(model, f)
        # model.save_model(self.model_output_path)
        y_pred = model.predict(self.test_dataset)
        y_prob = model.predict_proba(self.test_dataset)

        

        cm = confusion_matrix(self.y_test_data, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Paid (0)", "Denied (1)"])
        disp.plot(cmap=plt.cm.Blues)
        plt.title("Confusion Matrix")
        plt.show()
        acc = accuracy_score(self.y_test_data, y_pred)
        loss = log_loss(self.y_test_data, y_prob)
        print(classification_report(self.y_test_data, y_pred, target_names=["Paid (0)", "Denied (1)"]))

        # 4. Print F1 score explicitly
        f1 = f1_score(self.y_test_data, y_pred)
        print(f"F1 Score: {f1:.4f}")
        print(f"Test Accuracy: {acc:.4f}")
        print(f"Test LogLoss: {loss:.4f}")
        
        logging.info(f"Succesfully saved the model on path: {output_model_path}")


def process_model_training():
    """
    The following function is used to process the
    training of Catboost model by following steps:
    1) Preparing the dataset using the Dataclass.
    2) Starting the training of model
    3) Testing the model on test set. 
    """
    
    if not os.path.exists(model_parameters):
        logging.error("Model Parameters file not found.")
    else:
        with open(model_parameters, 'r') as catboost_parameters:
            model_params = json.load(catboost_parameters)
    
    iterations = model_params.get("iterations")
    if not os.path.exists(f"{output_model_path}_{iterations}"):
        os.mkdir(f"{output_model_path}_{iterations}")
    # else:
    #     os.chmod(f"{output_model_path}_{iterations}", stat.S_IWRITE)
    #     os.remove(f"{output_model_path}_{iterations}")
            
    model_output_path = f"{output_model_path}_{iterations}"        
    dataset_config = DataclassConfig(
        file_path = dataset_file,
        target_variable = "IsDenied",
    )
    
    dataset = DatasetLoader(dataset_config)
    train_pool, test_pool, y_test = dataset.get_data_pooling()
    
    catboost_training = CatBoostDenialClassifier(train_pool, test_pool, y_test, model_params, model_output_path)
    catboost_training.train_model()
    print("done")
process_model_training()    