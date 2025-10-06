# Add to modules/clinical_decision.py
class ClinicalDecisionSupport:
    def treatment_recommendations(self, patient_data, biomarker_profile):
        """Suggest treatments based on biomarker profile"""
        recommendations = {
            'sorafenib': self.evaluate_sorafenib_eligibility(biomarker_profile),
            'immunotherapy': self.evaluate_immunotherapy_eligibility(biomarker_profile),
            'local_ablation': self.evaluate_ablation_eligibility(patient_data),
            'transplant': self.evaluate_transplant_eligibility(patient_data)
        }
        return recommendations
    
    def clinical_guideline_alignment(self, recommendations):
        """Check if recommendations align with NCCN/ESMO guidelines"""
        pass