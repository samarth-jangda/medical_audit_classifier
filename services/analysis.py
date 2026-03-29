import json,argparse
from tqdm import tqdm
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# # Load dataset
# df = pd.read_csv("/home/samarth/development/project_md_audit/data/train/md_audit_train_features.csv")

# df = df.drop(columns = ["CaseId", "CaseDetailId", "CaseLineId", "NonCoveredChargeAmt", "CopayStatusCode"])
# # Compute correlation matrix
# corr_matrix = df.corr(numeric_only=True)

# # Plot heatmap
# plt.figure(figsize=(12,8))
# sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")

# plt.title("Feature Correlation Matrix")
# plt.savefig("/home/samarth/development/project_md_audit/data/train/data_correlation_matrix.png")
# plt.show()


# script parameters
decoder_base_url = "/home/samarth/development/project_md_audit/data/decoders"
decoder_files_names = "drug_uoms.json national_drug_codes.json filing_indicator.json npi_dataset.json procedure_codes.json procedure_modifier.json"
icd_10_file = f"{decoder_base_url}/diagnosis_codes.csv"
md_audit_dataset = "/home/samarth/development/project_md_audit/data/train/md_audit_train_features.csv" 

class DecodeMedicalDataset:
    def __init__(self, decoders_file_names):
        self.md_audit_dataset = pd.read_csv(md_audit_dataset)
        self.decoder = {
            "drug_uoms": None,
            "filing_indicator": None,
            "national_drug_codes": None,
            "npi_dataset": None,
            "procedure_codes": None,
            "procedure_modifier": None
        }
        for file in decoders_file_names:
            file_name = file.split(".json")[0]
            file_path = decoder_base_url + "/" + file
            with open(file_path, 'r') as decoder_file:
                self.decoder[file_name] = json.load(decoder_file)
        self.icd_codes = pd.read_csv(icd_10_file)     



    def decode_national_drug_code(self):
        """
        4-4-2, 5-3-2, 5-4-1
        fetch all the product_codes and then match
        drug-NDC file
        """
        product_drugs_data = {
            "product_ndc_prefix": [],
            "product_ndc": [],
            "product_type": [],
            "generic_name": [],
            "labeler_name": [],
            "dosage_form": [],
            "drug_strength": []
        }
        # prepare only the relevant data
        for drug_data in tqdm(self.decoder["national_drug_codes"]['results'], desc = "Preparing National Drugs"):
            product_drugs_data["product_ndc"].append(drug_data['product_ndc'])
            product_drugs_data["product_ndc_prefix"].append(drug_data['product_ndc'].split("-")[0])
            product_drugs_data['product_type'].append(drug_data['product_type'])

            if 'generic_name' in list(drug_data.keys()):
                product_drugs_data['generic_name'].append(drug_data['generic_name'])
            else:
                product_drugs_data['generic_name'].append(drug_data['active_ingredients'][0]['name'])
            product_drugs_data['labeler_name'].append(drug_data['labeler_name'])
            product_drugs_data['dosage_form'].append(drug_data['dosage_form'])
            if 'active_ingredients' in list(drug_data.keys()):
                product_drugs_data['drug_strength'].append(drug_data['active_ingredients'][0]['strength'])
            else:
                product_drugs_data['drug_strength'].append("missing")    

        found_product_drug_code_data = {
            "product_type": [],
            "generic_name": [],
            "labeler_name": [],
            "dosage_form": [],
            "drug_strength": []
        }

        for procedure_code in tqdm(self.md_audit_dataset['NationalDrugCode'], desc="Preparing drugs data"):
            if len(procedure_code) == 8 and procedure_code[:5] + "-" + procedure_code[5:] in product_drugs_data["product_ndc"]:
                procedure_code_index = product_drugs_data['product_ndc_prefix'].index(procedure_code)
                found_product_drug_code_data['product_type'].append(product_drugs_data["product_type"][procedure_code_index])
                found_product_drug_code_data["generic_name"].append(product_drugs_data["generic_name"][procedure_code_index])
                found_product_drug_code_data["labeler_name"].append(product_drugs_data["labeler_name"][procedure_code_index])
                found_product_drug_code_data["dosage_form"].append(product_drugs_data["dosage_form"][procedure_code_index])
                found_product_drug_code_data["drug_strength"].append(product_drugs_data["drug_strength"][procedure_code_index])

            elif len(procedure_code) >=5 and procedure_code[:5] in product_drugs_data['product_ndc_prefix']:
                procedure_code_index = product_drugs_data['product_ndc_prefix'].index(procedure_code)
                found_product_drug_code_data['product_type'].append(product_drugs_data["product_type"][procedure_code_index])
                found_product_drug_code_data["generic_name"].append(product_drugs_data["generic_name"][procedure_code_index])
                found_product_drug_code_data["labeler_name"].append(product_drugs_data["labeler_name"][procedure_code_index])
                found_product_drug_code_data["dosage_form"].append(product_drugs_data["dosage_form"][procedure_code_index])
                found_product_drug_code_data["drug_strength"].append(product_drugs_data["drug_strength"][procedure_code_index])
            else:
                found_product_drug_code_data['product_type'].append("missing")
                found_product_drug_code_data["generic_name"].append("missing")
                found_product_drug_code_data["labeler_name"].append("missing")
                found_product_drug_code_data["dosage_form"].append("missing")
                found_product_drug_code_data["drug_strength"].append("missing")    

        ndc_index = self.md_audit_dataset.columns.get_loc("NationalDrugCode")     
        self.md_audit_dataset.insert(ndc_index + 1, "Product Type", found_product_drug_code_data["product_type"])
        self.md_audit_dataset.insert(ndc_index + 2, "Generic Name", found_product_drug_code_data["generic_name"])
        self.md_audit_dataset.insert(ndc_index + 3, "Labeler Name", found_product_drug_code_data["labeler_name"])
        self.md_audit_dataset.insert(ndc_index + 4, "Dosage Form", found_product_drug_code_data["dosage_form"])
        self.md_audit_dataset.insert(ndc_index + 5, "Drug Strength", found_product_drug_code_data["drug_strength"])

    def decode_procedure_code(self):
        """
        procedure_codes.json
        """    

    def decode_procedure_modifiers(self):
        """
        procedure_modifier.json
        """    

    def decode_principal_diagnosis_code(self):
        """
        diagnosis codes file
        """    
 
    def decode_diagnosis_codes(self):
        """
        same data as in principal diagnosis code
        ICD10 codes
        decoding diagnosis codes 1, 2, 3, 4
        """    

    def decode_national_drug_uom(self):
        """
        drug_uoms.json
        """    
    
    def decode_rendering_provider_npi(self):
        """
        npi_dataset.json
        """    

    def decode_claim_filing_indicator(self):
        """
        filing_indicator.json
        """    

    def decode_payor_responsibility_seq_no(self):
        """
        1: Primary
        2: Secondary
        3: Tertiary
        """    

    def decode_frequency_code(self):
        """
        1: original_claim
        7: corrected_claim
        8: cancelled_claim
        """

class RelationshipAnalysis:
    def __init__(self):
        pass

def process_decoding_and_analysis():
    """
    
    """
    
    decoders_list = decoder_files_names.split(" ")
    medical_decoder_class = DecodeMedicalDataset(decoders_list)
    medical_decoder_class.decode_national_drug_code()

process_decoding_and_analysis()
