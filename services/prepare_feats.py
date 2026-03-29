import numpy as np
import pandas as pd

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

def features(dataframe):
    modifiers_to_track = ['25', '59', '26', 'TC', 'GP']
    modifier_cols = ['ProcedureModifier1', 'ProcedureModifier2', 'ProcedureModifier3', 'ProcedureModifier4']

    # Create the new columns by summing the occurrences across the modifier columns
    for mod in modifiers_to_track:
        column_name = f'modifier_{mod}'
        # Check equality and sum across columns (axis=1)
        dataframe[column_name] = (dataframe[modifier_cols] == mod).sum(axis=1)
    # List of the specific modifier feature columns
    modifier_features = ['modifier_25', 'modifier_59', 'modifier_26', 'modifier_TC', 'modifier_GP']

    # Create 'modifier_count' as the sum of these columns
    dataframe['modifier_count'] = dataframe[modifier_features].sum(axis=1)
    dataframe = dataframe.drop(columns=['ProcedureModifier1', 'ProcedureModifier2', 'ProcedureModifier3', 'ProcedureModifier4','modifier_25','modifier_26','modifier_TC','modifier_count'])

    #Feature engineering
    dataframe['CaseCreateDate'] = pd.to_datetime(dataframe['CaseCreateDate'])
    dataframe['FromServiceDate'] = pd.to_datetime(dataframe['FromServiceDate'])
    dataframe['ToServiceDate'] = pd.to_datetime(dataframe['ToServiceDate'])
    dataframe['ServiceDurationDays'] = (
    dataframe['ToServiceDate'] - dataframe['FromServiceDate']
    ).dt.days

    dataframe['ClaimSubmissionDelay'] = (
        dataframe['CaseCreateDate'] - dataframe['ToServiceDate']
    ).dt.days

    dataframe = dataframe.drop(columns=['CaseCreateDate', 'FromServiceDate', 'ToServiceDate'])
    # Fill TaxonomyCode with mode
    taxonomy_mode = dataframe['TaxonomyCode'].mode()[0]
    dataframe['TaxonomyCode'] = dataframe['TaxonomyCode'].fillna(taxonomy_mode)

    # Fill remaining AgeCategory by ensuring bins cover all ages
    bins = [0, 3, 12, 19, 35, 59, 150]
    labels = ['Toddler', 'Child', 'Teenager', 'Young Adult', 'Adult', 'Senior']
    dataframe['AgeCategory'] = pd.cut(dataframe['AgeAtEncounter'], bins=bins, labels=labels, include_lowest=True)

    # Create the new label column
    dataframe['TaxonomyLabel'] = dataframe['TaxonomyCode'].apply(get_taxonomy_label)        

        # 1. Target Encoding for ProcedureCode (Historical risk)
    # procedure_denial_map = dataframe.groupby('ProcedureCode')['IsDenied'].mean().to_dict()
    # dataframe['Procedure_Denial_Rate'] = dataframe['ProcedureCode'].map(procedure_denial_map)

    # 2. Add derived interaction features
    # Clipping values to 0 to prevent log(negative) errors
    dataframe['ChargePerUnit'] = dataframe['TotalChargeAmt'] / dataframe['ServiceUnits'].replace(0, 1)
    dataframe['Log_TotalChargeAmt'] = np.log1p(dataframe['TotalChargeAmt'].clip(lower=0))
    dataframe['Log_ClaimSubmissionDelay'] = np.log1p(dataframe['ClaimSubmissionDelay'].clip(lower=0))
    dataframe['LineSizeCategory'] = pd.cut(dataframe['LineNumber'], bins=[0, 1, 5, 20, 100], labels=['Single', 'Small', 'Medium', 'Large'])
    dataframe['Age_Charge_Interaction'] = dataframe['AgeAtEncounter'] * dataframe['Log_TotalChargeAmt']
    dataframe['LineSizeCategory'] = pd.cut(dataframe['LineNumber'], bins=[0, 1, 5, 20, 100], labels=['Single', 'Small', 'Medium', 'Large'])
    dataframe['IsHighDelay'] = (dataframe['ClaimSubmissionDelay'] > 30).astype(int)
    dataframe['IsMultiDayService'] = (dataframe['ServiceDurationDays'] > 0).astype(int)
    dataframe['Age_Charge_Interaction'] = dataframe['AgeAtEncounter'] * dataframe['Log_TotalChargeAmt']
    # Create binary indicator
    dataframe['IsDrugRelated'] = dataframe['NationalDrugQuantity'].notnull().astype(int)
    dataframe['has_drug_info'] = dataframe['NationalDrugQuantity'].notnull().astype(int)

    distribution = dataframe.groupby('has_drug_info')['IsDenied'].mean() * 100
    # Drop the original sparse numerical column and the temp flag
    dataframe = dataframe.drop(columns=['NationalDrugQuantity', 'has_drug_info'])
    dataframe["ChargePerDay"] = dataframe['TotalChargeAmt'] / (dataframe['ServiceDurationDays'] + 1)
    dataframe["UnitsPerDay"]  = dataframe['ServiceUnits'] / (dataframe['ServiceDurationDays'] + 1)
    return dataframe