# The following script is used to prepare the features helpful in predicting whether 
# the insurance will be denied or approved
    # Procedure Code ↔ Diagnosis Code mismatch
    # Rendering Provider Specialty ↔ Procedure Code mismatch
    # Drug Code (NDC) ↔ Diagnosis Code mismatch
    # Drug UOM ↔ Drug Quantity inconsistency
    # Procedure Modifier ↔ Procedure Code mismatch
    # Service Units ↔ Procedure Code abnormal quantity
    # Provider Credential ↔ Procedure Code mismatch
    # Claim Frequency Code ↔ Claim Type inconsistency
    # Payer Responsibility Sequence ↔ Claim Filing Indicator mismatch
    # Provider Location ↔ Place of Service mismatch
    # Procedure Code ↔ Patient Age or Gender mismatch

import os
import argparse
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

parser = argparse.ArgumentParser(description = "",
                                 epilog = "",
                                 formatter_class = argparse.ArgumentDefaultsHelpFormatter)

parser.add_argument("--dataset-path", type = str, default = "", required = True,
                    help = "")

# testing script parameters
dataset_path = "data/train/md_audit_train.csv"

def get_taxonomy_label(taxonomy_code):
    taxonomy_map = {
        "207Q00000X": "Family Medicine",
        "207R00000X": "Internal Medicine",
        "208D00000X": "General Practice",
        "207P00000X": "Emergency Medicine",
        "207N00000X": "Dermatology",
        "207X00000X": "Orthopedic Surgery",
        "2085R0202X": "Diagnostic Radiology",
        "207RG0100X": "Gastroenterology",
        "207RC0000X": "Cardiology",
        "207V00000X": "Obstetrics Gynecology",
        "207W00000X": "Ophthalmology",
        "207Y00000X": "Otolaryngology",
        "207T00000X": "Neurological Surgery",
        "207L00000X": "Anesthesiology",
        "207VM0101X": "Sports Medicine",
        "363L00000X": "Nurse Practitioner",
        "363A00000X": "Physician Assistant",
        "225100000X": "Physical Therapy",
        "208600000X": "General Surgery",
        "2084P0800X": "Psychiatry"
    }
    if pd.isna(taxonomy_code) or taxonomy_code is None:
        return "Unknown"
    return taxonomy_map.get(str(taxonomy_code).strip(), "Other")

class ModelFeaturizer:
    """
    NOTE: The features will be prepared on the basis of column 1 values
    """
    def __init__(self, column_list, dataset, target_name):
        self.column_list = column_list # ---------> list of column names
        self.dataset = dataset
        self.target_variable_name = target_name
        self.features = {
            "counts": [],
            "conditional_probability": [],
            "mismatch_score": [],
            "popularity_rank": [],
            "historical_rate": []
        }

    def find_value_counts(self, column_list, values):
        """
        The following function is used to find the counts
        of value occuring in both the given columns :
        column_1 and column_2 
        """
        value_counts = (
            (self.dataset[column_list[0]] == values[0]) & 
            (self.dataset[column_list[1]] == values[1]) & 
            (self.dataset[column_list[2]] == values[2])).sum()
        self.features['counts'].append(int(value_counts))
        return int(value_counts)
        
    def conditional_probability(self, target_column_name,target_value, counts):
        """
        The following function is used to find the 
        conditional probability if values occuring
        in both given columns: column_1 and column_2
        """
        # find the probability of target value for values of columns in column list
        
        target_value_count = ((self.dataset[target_column_name] == target_value)).sum()
        target_conditional_probability = counts / target_value_count
        self.features['conditional_probability'].append(float(target_conditional_probability))
        return float(target_conditional_probability)
    
    def mismatch_score(self, conditional_probability):
        """
        The following function is used to find the 
        mismatch score of values occuring in both
        the given columns: column_1 and column_2
        """
        m_match_score = 1 - conditional_probability
        self.features['mismatch_score'].append(m_match_score)
        return m_match_score

    def popularity_rank(self, columns_list, columns_data):
        """
        The following function is used to rank out
        the values occuring in both provided columns:
        column_1 and column_2
        """
        # popularity is inversely proportional to count
        counts = []
        
        for idx,values in columns_data.iterrows():
            value_counts = (
                (self.dataset[columns_list[0]] == values[columns_list[0]]) & 
                (self.dataset[columns_list[1]] == values[columns_list[1]])).sum()
            counts.append(int(value_counts))
        sorted_list = list(set(sorted(counts)))
        rank_list = [idx+1 for idx,n in enumerate(sorted_list)]
        for c in counts:
            c_idx = sorted_list.index(c)
            count_rank = rank_list[c_idx]
            self.features['popularity_rank'].append(count_rank)        
        return value_counts
    
    def historical_approval_denial_rate(self, columns_list, values):
        """
        The following function is used find the denied
        or approval rate for every value occuring in
        both the provided columns as : column_1 and column_2
        """
        

    def process_featurizer(self):
        """
        The following function is used to carry out all
        the operation required to calculate the counts,
        conditional_provbability, mismatch_score, popularity_rank
        and historical approval rate
        """
        for relation_columns in tqdm(self.column_list, desc = "Preparing features"):
            column_1 = relation_columns[0]
            column_2 = relation_columns[1]
            columns_dataset = self.dataset[[column_1,column_2,self.target_variable_name]]
            for idx,row_data in columns_dataset.iterrows():
                value_1 = row_data[column_1] if not pd.isna(row_data[column_1]) else 0
                value_2 = row_data[column_2] if not pd.isna(row_data[column_1]) else 0
                target_value = row_data[self.target_variable_name]
                counts = self.find_value_counts([column_1,column_2, self.target_variable_name] , [value_1, value_2, target_value])
                cp = self.conditional_probability(self.target_variable_name,target_value,counts)
                mm_score = self.mismatch_score(cp)
            # calculate the popularity_rank and historical approval rate at the end 
            # self.historical_approval_denial_rate([column_1,column_2,self.target_variable_name],[value_1,value_2,target_value])
            pop_rank = self.popularity_rank([column_1,column_2],columns_dataset)
        
            self.dataset[f"{column_1}_{column_2}_counts"] = self.features['counts']
            self.dataset[f"{column_1}_{column_2}_conditional_probability"] = self.features['conditional_probability']
            self.dataset[f"{column_1}_{column_2}_mismatch_score"] = self.features['mismatch_score']
            self.dataset[f"{column_1}_{column_2}_popularity_rank"] = self.features['popularity_rank']
            
            self.features['counts'] = []
            self.features['conditional_probability'] = []
            self.features['mismatch_score'] = []
            self.features['popularity_rank'] = []
        
            # saving list of data into dataframe
            base_path = "/".join(dataset_path.split("/")[:2])
        self.dataset.to_csv(f"{base_path}/features_data.csv")        
        print(columns_dataset)

def feature_worker(args):
    """
    The following function is used to prepare the features
    of the following relationships:
        1) Procedure Code ↔ Diagnosis Code mismatch
        2) Rendering Provider Specialty ↔ Procedure Code mismatch
        3) Drug Code (NDC) ↔ Diagnosis Code mismatch
        4) Drug UOM ↔ Drug Quantity inconsistency
        5) Procedure Modifier ↔ Procedure Code mismatch
        6) Service Units ↔ Procedure Code abnormal quantity
        7) Provider Credential ↔ Procedure Code mismatch
        8) Claim Frequency Code ↔ Claim Type inconsistency
        9) Payer Responsibility Sequence ↔ Claim Filing Indicator mismatch
        10) Provider Location ↔ Place of Service mismatch
        11) Procedure Code ↔ Patient Age or Gender mismatch
    """
    column_pair, dataset, target = args
    initialize_featurizer_class = ModelFeaturizer([column_pair], dataset, target)
    initialize_featurizer_class.process_featurizer()
    
            
def process_dataset():
    """
    The following function is used to prepare the features
    of the following relationships:
        1) Procedure Code ↔ Diagnosis Code mismatch
        2) Rendering Provider Specialty ↔ Procedure Code mismatch
        3) Drug Code (NDC) ↔ Diagnosis Code mismatch
        4) Drug UOM ↔ Drug Quantity inconsistency
        5) Procedure Modifier ↔ Procedure Code mismatch
        6) Service Units ↔ Procedure Code abnormal quantity
        7) Provider Credential ↔ Procedure Code mismatch
        8) Claim Frequency Code ↔ Claim Type inconsistency
        9) Payer Responsibility Sequence ↔ Claim Filing Indicator mismatch
        10) Provider Location ↔ Place of Service mismatch
        11) Procedure Code ↔ Patient Age or Gender mismatch
    """
    
    read_dataset = pd.read_csv(dataset_path)[:50000]
    
    # Create the new label column
    read_dataset['TaxonomyLabel'] = read_dataset['TaxonomyCode'].apply(get_taxonomy_label) 
    
      # Fill remaining AgeCategory by ensuring bins cover all ages
    bins = [0, 3, 12, 19, 35, 59, 150]
    labels = ['Toddler', 'Child', 'Teenager', 'Young Adult', 'Adult', 'Senior']
    read_dataset['AgeCategory'] = pd.cut(read_dataset['AgeAtEncounter'], bins=bins, labels=labels, include_lowest=True)
    
        #Feature engineering
    read_dataset['CaseCreateDate'] = pd.to_datetime(read_dataset['CaseCreateDate'])
    read_dataset['FromServiceDate'] = pd.to_datetime(read_dataset['FromServiceDate'])
    read_dataset['ToServiceDate'] = pd.to_datetime(read_dataset['ToServiceDate'])
    
    read_dataset['ServiceDurationDays'] = (
    read_dataset['ToServiceDate'] - read_dataset['FromServiceDate']
    ).dt.days
    
    read_dataset['Creation_Service_Date_Gap'] = (
        read_dataset['FromServiceDate'] - read_dataset['CaseCreateDate']
    ).dt.days
    
    model_featurizer_dataset = [
        ["CaseDetailId", "ProcedureCode"],
        ["ProcedureCode","PrincipalDiagCode"],
        ["RenderingProviderNPI", "ProcedureCode"],
        ["NationalDrugCode", "PrincipalDiagCode"],
        ["ProcedureCode", "ProcedureModifier2"],
        ["ProcedureCode", "ProcedureModifier3"],
        ["ProcedureCode", "ProcedureModifier4"],
        ["CaseDetailId", "PrincipalDiagCode"],
        ["ClaimFilingIndCd","PayorResponsibilitySeqNo"],
        ["ProcedureCode", "AgeAtEncounter"],
        ["ProcedureCode", "AgeCategory"],
        ["ProcedureCode", "TaxonomyCode"],
        ["AgeAtEncounter", "ServiceDurationDays"],
        ["ProcedureCode", "Creation_Service_Date_Gap"]
    ]
    args_list = [(pair, read_dataset, 'IsDenied') for pair in model_featurizer_dataset]
    initialize_featurizer_class = ModelFeaturizer(model_featurizer_dataset, read_dataset, "IsDenied")
    initialize_featurizer_class.process_featurizer()            

process_dataset()

# if "__main__" == __name__:     
# ["CaseDetailId", "ProcedureCode"],
# ["ProcedureCode","PrincipalDiagCode"],
# ["RenderingProviderNPI", "ProcedureCode"],
# ["NationalDrugCode", "PrincipalDiagCode"],
# ["ProcedureCode", "ProcedureModifier2"],
# ["ProcedureCode", "ProcedureModifier3"],
# ["ProcedureCode", "ProcedureModifier4"],
# ["CaseDetailId", "PrincipalDiagCode"],
# ["ClaimFilingIndCd","PayorResponsibilitySeqNo"],
# ["ProcedureCode", "AgeAtEncounter"],
# ["ProcedureCode", "AgeCategory"],
# ["ProcedureCode", "TaxonomyCode"],
# ["AgeAtEncounter", "ServiceDurationDays"],
# ["ProcedureCode", "Creation_Service_Date_Gap"]