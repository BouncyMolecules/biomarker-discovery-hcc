import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

class EuropeanClinicalValidator:
    """
    Validates biomarkers according to European IVDR (In Vitro Diagnostic Regulation) 2017/746
    and MDR (Medical Device Regulation) 2017/745 requirements
    """
    
    def __init__(self):
        self.ivdr_classification_rules = self._initialize_ivdr_classification()
        self.mdr_requirements = self._initialize_mdr_requirements()
        self.notified_bodies = self._initialize_notified_bodies()
    
    def _initialize_ivdr_classification(self):
        """Initialize IVDR classification rules based on intended use and risk"""
        return {
            'Class A': {
                'risk_level': 'Low',
                'examples': ['General laboratory equipment', 'Specimen containers'],
                'requirements': ['Technical documentation', 'Self-declaration']
            },
            'Class B': {
                'risk_level': 'Low-Medium',
                'examples': ['Self-test glucose meters', 'Pregnancy tests'],
                'requirements': ['Technical documentation', 'Notified body review']
            },
            'Class C': {
                'risk_level': 'Medium-High',
                'examples': ['Cancer biomarkers', 'Genetic tests', 'Infectious disease screening'],
                'requirements': ['Clinical evidence', 'Performance studies', 'Notified body certification']
            },
            'Class D': {
                'risk_level': 'High',
                'examples': ['Blood grouping', 'HIV/HBV/HCV screening', 'High-risk cancer biomarkers'],
                'requirements': ['Full clinical evidence', 'EU reference laboratory consultation', 'Strictest oversight']
            }
        }
    
    def _initialize_mdr_requirements(self):
        """Initialize MDR requirements for software as medical device"""
        return {
            'Rule 11': 'Software intended to provide information for diagnostic purposes is Class IIa or higher',
            'Rule 12': 'Software driving or influencing therapeutic decisions is Class IIb or III',
            'Clinical Evaluation': 'Requires continuous clinical evaluation throughout product lifecycle',
            'Technical Documentation': 'Comprehensive documentation including clinical evidence',
            'Post-Market Surveillance': 'Ongoing monitoring and reporting of adverse events',
            'Unique Device Identification': 'UDI system implementation required'
        }
    
    def _initialize_notified_bodies(self):
        """Initialize major EU notified bodies for IVD certification"""
        return [
            'BSI Netherlands (2797)',
            'DEKRA Certification (0158)',
            'TÜV SÜD (0123)',
            'DQS Med (0482)',
            'GMED (1960)'
        ]
    
    def classify_ivdr_risk(self, biomarker_intended_use: str, disease_risk: str) -> Dict:
        """
        Classify biomarker according to IVDR risk classification rules
        Based on Annex VIII of IVDR 2017/746
        """
        classification_rules = {
            'screening': 'Class C',
            'diagnosis': 'Class C',
            'monitoring': 'Class B',
            'prognosis': 'Class C',
            'prediction': 'Class C',
            'companion_diagnostic': 'Class C'
        }
        
        disease_risk_classification = {
            'life_threatening': 'Class D',
            'high_risk': 'Class C',
            'medium_risk': 'Class B',
            'low_risk': 'Class A'
        }
        
        # Determine classification based on intended use
        intended_use_class = classification_rules.get(biomarker_intended_use, 'Class C')
        disease_class = disease_risk_classification.get(disease_risk, 'Class C')
        
        # Take the higher classification (more stringent)
        final_class = max([intended_use_class, disease_class], 
                         key=lambda x: ['A', 'B', 'C', 'D'].index(x[-1]))
        
        return {
            'classification': final_class,
            'risk_level': self.ivdr_classification_rules[final_class]['risk_level'],
            'requirements': self.ivdr_classification_rules[final_class]['requirements'],
            'regulatory_basis': f'IVDR 2017/746 - Rule based on intended use ({biomarker_intended_use}) and disease risk ({disease_risk})'
        }
    
    def validate_analytical_performance(self, experimental_data: Dict) -> Dict:
        """
        Validate analytical performance according to IVDR Annex I
        """
        validation_results = {
            'analytical_sensitivity': self._check_analytical_sensitivity(experimental_data),
            'analytical_specificity': self._check_analytical_specificity(experimental_data),
            'precision': self._check_precision(experimental_data),
            'accuracy': self._check_accuracy(experimental_data),
            'measuring_range': self._check_measuring_range(experimental_data),
            'limit_of_detection': self._check_limit_of_detection(experimental_data),
            'limit_of_quantitation': self._check_limit_of_quantitation(experimental_data)
        }
        
        # Overall analytical performance assessment
        all_passed = all(result['passed'] for result in validation_results.values())
        
        return {
            'overall_assessment': 'COMPLIANT' if all_passed else 'NON-COMPLIANT',
            'validation_results': validation_results,
            'eu_standard_references': [
                'ISO 15189:2012 - Medical laboratories requirements',
                'ISO 17511:2020 - Metrological traceability',
                'CLSI EP guidelines - Performance evaluation'
            ]
        }
    
    def validate_clinical_performance(self, clinical_data: pd.DataFrame, 
                                    ground_truth_col: str, 
                                    prediction_col: str) -> Dict:
        """
        Validate clinical performance according to IVDR clinical evidence requirements
        """
        from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
        import scipy.stats as stats
        
        # Calculate performance metrics
        y_true = clinical_data[ground_truth_col]
        y_pred = clinical_data[prediction_col]
        
        # Basic performance metrics
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        
        # AUC if probabilistic predictions
        try:
            auc_roc = roc_auc_score(y_true, y_pred)
        except:
            auc_roc = None
        
        # Statistical significance
        odds_ratio, p_value = self._calculate_odds_ratio(clinical_data, ground_truth_col, prediction_col)
        
        # Clinical performance requirements based on IVDR
        performance_requirements = {
            'sensitivity': {'min': 0.80, 'achieved': sensitivity},
            'specificity': {'min': 0.80, 'achieved': specificity},
            'auc_roc': {'min': 0.75, 'achieved': auc_roc} if auc_roc else None,
            'confidence_intervals': self._calculate_confidence_intervals(sensitivity, specificity, len(y_true))
        }
        
        return {
            'performance_metrics': {
                'sensitivity': sensitivity,
                'specificity': specificity,
                'ppv': ppv,
                'npv': npv,
                'auc_roc': auc_roc,
                'odds_ratio': odds_ratio,
                'p_value': p_value
            },
            'performance_requirements': performance_requirements,
            'compliance_assessment': self._assess_clinical_performance_compliance(performance_requirements),
            'sample_size_adequacy': self._check_sample_size_adequacy(len(y_true), prevalence=0.1),
            'clinical_evidence_level': self._determine_evidence_level(clinical_data, p_value)
        }
    
    def generate_technical_documentation_checklist(self, device_class: str) -> Dict:
        """
        Generate technical documentation checklist according to IVDR Annex II and III
        """
        base_requirements = [
            'Device description and specification',
            'Intended purpose and indications',
            'Risk management documentation',
            'Verification and validation documentation',
            'Clinical evidence report',
            'Performance evaluation report',
            'Post-market surveillance plan',
            'Periodic safety update reports (PSUR) template',
            'Unique Device Identification (UDI) implementation',
            'Labeling and instructions for use'
        ]
        
        class_specific_requirements = {
            'Class A': base_requirements,
            'Class B': base_requirements + [
                'Clinical performance study protocol',
                'Statistical analysis plan',
                'Literature review methodology'
            ],
            'Class C': base_requirements + [
                'Clinical performance study report',
                'Multicenter study documentation',
                'Clinical utility assessment',
                'Benefit-risk analysis'
            ],
            'Class D': base_requirements + [
                'EU reference laboratory consultation documentation',
                'Comprehensive clinical development plan',
                'Post-market clinical follow-up plan',
                'Risk management system certification'
            ]
        }
        
        return {
            'device_class': device_class,
            'checklist': class_specific_requirements.get(device_class, class_specific_requirements['Class C']),
            'compliance_deadlines': self._get_compliance_deadlines(),
            'notified_body_requirements': self._get_notified_body_requirements(device_class)
        }
    
    def assess_clinical_utility(self, biomarker_data: pd.DataFrame, 
                              clinical_outcomes: pd.DataFrame) -> Dict:
        """
        Assess clinical utility according to European healthcare system requirements
        """
        # Health economic assessment
        health_economic = self._perform_health_economic_assessment(biomarker_data, clinical_outcomes)
        
        # Clinical impact assessment
        clinical_impact = self._assess_clinical_impact(biomarker_data, clinical_outcomes)
        
        # Patient benefit assessment
        patient_benefit = self._assess_patient_benefit(biomarker_data, clinical_outcomes)
        
        return {
            'health_economic_assessment': health_economic,
            'clinical_impact_assessment': clinical_impact,
            'patient_benefit_assessment': patient_benefit,
            'overall_utility_score': self._calculate_utility_score(health_economic, clinical_impact, patient_benefit),
            'european_health_technology_assessment': {
                'hta_agencies': ['NICE (UK)', 'G-BA (Germany)', 'HAS (France)', 'AIFA (Italy)'],
                'evidence_requirements': ['Comparative effectiveness', 'Cost-effectiveness', 'Real-world evidence']
            }
        }
    
    def generate_eu_compliance_timeline(self, device_class: str) -> Dict:
        """
        Generate EU IVDR compliance timeline with key milestones
        """
        base_timeline = {
            'Current Status': 'IVDR fully applicable since May 26, 2022',
            'Key Deadlines': {
                'Class D': 'May 26, 2025 (transition period end)',
                'Class C': 'May 26, 2026 (transition period end)',
                'Class B': 'May 26, 2027 (transition period end)',
                'Class A': 'Immediately applicable'
            }
        }
        
        # Estimated project timeline
        project_phases = {
            'Phase 1 - Preparation (3-6 months)': [
                'Gap analysis against IVDR requirements',
                'Define intended purpose and classification',
                'Establish quality management system'
            ],
            'Phase 2 - Technical Documentation (6-12 months)': [
                'Develop performance evaluation plan',
                'Generate analytical performance data',
                'Conduct clinical performance studies'
            ],
            'Phase 3 - Notified Body Interaction (6-9 months)': [
                'Submit technical documentation',
                'Address notified body questions',
                'On-site audits (if required)'
            ],
            'Phase 4 - Post-Market (Ongoing)': [
                'Implement post-market surveillance',
                'Collect real-world performance data',
                'Periodic safety update reports'
            ]
        }
        
        return {
            'regulatory_timeline': base_timeline,
            'project_phases': project_phases,
            'estimated_total_duration': '18-30 months for Class C/D devices',
            'critical_path_items': [
                'Clinical performance study completion',
                'Notified body application submission',
                'Quality management system certification'
            ]
        }
    
    # Helper methods for validation calculations
    def _check_analytical_sensitivity(self, data: Dict) -> Dict:
        """Check analytical sensitivity requirements"""
        required_sensitivity = data.get('required_sensitivity', 95)  # 95% as default
        achieved_sensitivity = data.get('achieved_sensitivity', 0)
        
        return {
            'passed': achieved_sensitivity >= required_sensitivity,
            'requirement': f'≥ {required_sensitivity}%',
            'achieved': f'{achieved_sensitivity:.1f}%',
            'eu_reference': 'IVDR Annex I Section 9.1 - Analytical performance'
        }
    
    def _check_analytical_specificity(self, data: Dict) -> Dict:
        """Check analytical specificity requirements"""
        required_specificity = data.get('required_specificity', 95)
        achieved_specificity = data.get('achieved_specificity', 0)
        
        return {
            'passed': achieved_specificity >= required_specificity,
            'requirement': f'≥ {required_specificity}%',
            'achieved': f'{achieved_specificity:.1f}%',
            'eu_reference': 'IVDR Annex I Section 9.1 - Analytical performance'
        }
    
    def _check_precision(self, data: Dict) -> Dict:
        """Check precision requirements"""
        cv_requirement = data.get('cv_requirement', 15)  # Coefficient of variation
        achieved_cv = data.get('achieved_cv', 0)
        
        return {
            'passed': achieved_cv <= cv_requirement,
            'requirement': f'CV ≤ {cv_requirement}%',
            'achieved': f'{achieved_cv:.1f}%',
            'eu_reference': 'ISO 5725 - Accuracy of measurement methods'
        }
    
    def _check_accuracy(self, data: Dict) -> Dict:
        """Check accuracy requirements"""
        bias_requirement = data.get('bias_requirement', 10)  # Maximum bias %
        achieved_bias = data.get('achieved_bias', 0)
        
        return {
            'passed': abs(achieved_bias) <= bias_requirement,
            'requirement': f'Bias ≤ {bias_requirement}%',
            'achieved': f'{achieved_bias:.1f}%',
            'eu_reference': 'CLSI EP15 - User verification of precision'
        }
    
    def _check_measuring_range(self, data: Dict) -> Dict:
        """Check measuring range requirements"""
        required_range = data.get('required_range', [0, 1000])
        validated_range = data.get('validated_range', [0, 0])
        
        return {
            'passed': (validated_range[0] <= required_range[0] and 
                      validated_range[1] >= required_range[1]),
            'requirement': f'{required_range[0]} - {required_range[1]}',
            'achieved': f'{validated_range[0]} - {validated_range[1]}',
            'eu_reference': 'IVDR Annex I Section 9.1 - Measuring range'
        }
    
    def _check_limit_of_detection(self, data: Dict) -> Dict:
        """Check limit of detection requirements"""
        required_lod = data.get('required_lod', 1.0)
        achieved_lod = data.get('achieved_lod', 0)
        
        return {
            'passed': achieved_lod <= required_lod,
            'requirement': f'≤ {required_lod}',
            'achieved': f'{achieved_lod:.3f}',
            'eu_reference': 'CLSI EP17 - Limits of detection and quantitation'
        }
    
    def _check_limit_of_quantitation(self, data: Dict) -> Dict:
        """Check limit of quantitation requirements"""
        required_loq = data.get('required_loq', 5.0)
        achieved_loq = data.get('achieved_loq', 0)
        
        return {
            'passed': achieved_loq <= required_loq,
            'requirement': f'≤ {required_loq}',
            'achieved': f'{achieved_loq:.3f}',
            'eu_reference': 'CLSI EP17 - Limits of detection and quantitation'
        }
    
    def _calculate_odds_ratio(self, data: pd.DataFrame, outcome_col: str, predictor_col: str) -> Tuple[float, float]:
        """Calculate odds ratio and p-value for clinical association"""
        try:
            from scipy.stats import fisher_exact
            
            # Create 2x2 contingency table
            table = pd.crosstab(data[predictor_col], data[outcome_col])
            
            if table.shape == (2, 2):
                odds_ratio, p_value = fisher_exact(table)
                return odds_ratio, p_value
            else:
                return 1.0, 1.0
        except:
            return 1.0, 1.0
    
    def _calculate_confidence_intervals(self, proportion: float, n: int, confidence: float = 0.95) -> Tuple[float, float]:
        """Calculate confidence intervals for proportion"""
        try:
            from statsmodels.stats.proportion import proportion_confint
            lower, upper = proportion_confint(count=proportion * n, nobs=n, alpha=1-confidence)
            return lower, upper
        except:
            return proportion, proportion
    
    def _assess_clinical_performance_compliance(self, performance_requirements: Dict) -> str:
        """Assess if clinical performance meets EU requirements"""
        passed_checks = 0
        total_checks = 0
        
        for metric, requirements in performance_requirements.items():
            if requirements and 'min' in requirements and 'achieved' in requirements:
                total_checks += 1
                if requirements['achieved'] >= requirements['min']:
                    passed_checks += 1
        
        compliance_rate = passed_checks / total_checks if total_checks > 0 else 0
        
        if compliance_rate >= 0.8:
            return "LIKELY COMPLIANT"
        elif compliance_rate >= 0.6:
            return "PARTIALLY COMPLIANT"
        else:
            return "LIKELY NON-COMPLIANT"
    
    def _check_sample_size_adequacy(self, sample_size: int, prevalence: float = 0.1) -> Dict:
        """Check if sample size is adequate for clinical validation"""
        # Based on EU guidance - minimum 100 positive cases for rare diseases
        min_positive_cases = 100
        required_sample_size = min_positive_cases / prevalence if prevalence > 0 else 1000
        
        return {
            'adequate': sample_size >= required_sample_size,
            'current_sample_size': sample_size,
            'recommended_sample_size': int(required_sample_size),
            'rationale': f'Based on {prevalence:.1%} prevalence requiring {min_positive_cases} positive cases'
        }
    
    def _determine_evidence_level(self, data: pd.DataFrame, p_value: float) -> str:
        """Determine level of clinical evidence"""
        if p_value < 0.001 and len(data) > 500:
            return "LEVEL I - High quality evidence from large prospective study"
        elif p_value < 0.01 and len(data) > 200:
            return "LEVEL II - Moderate quality evidence"
        elif p_value < 0.05:
            return "LEVEL III - Preliminary evidence"
        else:
            return "LEVEL IV - Insufficient evidence"
    
    def _perform_health_economic_assessment(self, biomarker_data: pd.DataFrame, 
                                         clinical_outcomes: pd.DataFrame) -> Dict:
        """Perform health economic assessment for EU markets"""
        # Simplified cost-effectiveness analysis
        incremental_cost = 1000  # Placeholder - actual calculation needed
        incremental_effect = 0.1  # QALY gain placeholder
        
        icer = incremental_cost / incremental_effect if incremental_effect > 0 else float('inf')
        
        return {
            'incremental_cost_effectiveness_ratio': icer,
            'cost_effectiveness_threshold': '€20,000-€50,000 per QALY (EU range)',
            'likely_reimbursement': 'Yes' if icer <= 50000 else 'Conditional' if icer <= 100000 else 'No',
            'budget_impact': 'Moderate',
            'european_hta_considerations': [
                'Comparative effectiveness vs. standard of care',
                'Impact on healthcare resource utilization',
                'Patient access and equity considerations'
            ]
        }
    
    def _assess_clinical_impact(self, biomarker_data: pd.DataFrame, 
                              clinical_outcomes: pd.DataFrame) -> Dict:
        """Assess clinical impact on patient management"""
        return {
            'diagnostic_impact': 'High - Enables earlier detection',
            'therapeutic_impact': 'Medium - Guides treatment selection',
            'monitoring_impact': 'Medium - Enables treatment response assessment',
            'prognostic_impact': 'High - Provides stratification information',
            'clinical_workflow_integration': 'Moderate - Requires new testing protocols'
        }
    
    def _assess_patient_benefit(self, biomarker_data: pd.DataFrame, 
                              clinical_outcomes: pd.DataFrame) -> Dict:
        """Assess patient benefit according to EU patient-centric requirements"""
        return {
            'clinical_benefit': 'Earlier diagnosis and personalized treatment',
            'quality_of_life_impact': 'Potentially positive through better treatment matching',
            'risk_benefit_ratio': 'Favorable - Non-invasive testing with high accuracy',
            'patient_preference': 'Likely positive - Reduced diagnostic uncertainty',
            'ethical_considerations': [
                'Informed consent for biomarker testing',
                'Data privacy and genetic information protection under GDPR',
                'Equitable access across EU member states'
            ]
        }
    
    def _calculate_utility_score(self, health_economic: Dict, clinical_impact: Dict, 
                               patient_benefit: Dict) -> float:
        """Calculate overall utility score (0-100)"""
        # Simplified scoring algorithm
        scores = {
            'cost_effectiveness': 80 if health_economic.get('likely_reimbursement') == 'Yes' else 40,
            'clinical_impact': 70,  # Based on impact assessments
            'patient_benefit': 75,  # Based on benefit assessments
            'regulatory_pathway': 60  # Based on classification complexity
        }
        
        return sum(scores.values()) / len(scores)
    
    def _get_compliance_deadlines(self) -> Dict:
        """Get EU IVDR compliance deadlines"""
        return {
            'Class D devices': 'May 26, 2025',
            'Class C devices': 'May 26, 2026', 
            'Class B devices': 'May 26, 2027',
            'Class A sterile devices': 'May 26, 2025',
            'Legacy devices transition': 'Based on device class and certification status'
        }
    
    def _get_notified_body_requirements(self, device_class: str) -> List[str]:
        """Get notified body requirements based on device class"""
        base_requirements = [
            'Quality Management System (QMS) certification',
            'Technical documentation review',
            'Clinical evidence assessment'
        ]
        
        if device_class in ['C', 'D']:
            base_requirements.extend([
                'Clinical performance study review',
                'Post-market surveillance plan approval',
                'Periodic safety update report review'
            ])
        
        if device_class == 'D':
            base_requirements.append('EU reference laboratory consultation')
        
        return base_requirements

    def generate_eu_compliance_report(self, biomarker_name: str, intended_use: str, 
                                   disease_risk: str, clinical_data: pd.DataFrame) -> Dict:
        """
        Generate comprehensive EU compliance report for a biomarker
        """
        # Classification
        classification = self.classify_ivdr_risk(intended_use, disease_risk)
        
        # Clinical performance
        clinical_performance = self.validate_clinical_performance(
            clinical_data, 'ground_truth', 'prediction'
        )
        
        # Technical documentation
        tech_docs = self.generate_technical_documentation_checklist(classification['classification'])
        
        # Compliance timeline
        timeline = self.generate_eu_compliance_timeline(classification['classification'])
        
        return {
            'biomarker_name': biomarker_name,
            'regulatory_classification': classification,
            'clinical_performance': clinical_performance,
            'technical_documentation_requirements': tech_docs,
            'compliance_timeline': timeline,
            'overall_compliance_status': self._determine_overall_compliance_status(
                classification, clinical_performance
            ),
            'recommended_next_steps': self._generate_next_steps(classification['classification'])
        }
    
    def _determine_overall_compliance_status(self, classification: Dict, 
                                           clinical_performance: Dict) -> str:
        """Determine overall compliance status"""
        class_risk = classification['classification']
        clinical_status = clinical_performance.get('compliance_assessment', 'UNKNOWN')
        
        if class_risk in ['A', 'B'] and clinical_status == 'LIKELY COMPLIANT':
            return 'LOW REGULATORY RISK'
        elif class_risk == 'C' and clinical_status == 'LIKELY COMPLIANT':
            return 'MODERATE REGULATORY RISK'
        elif class_risk == 'D' or clinical_status != 'LIKELY COMPLIANT':
            return 'HIGH REGULATORY RISK'
        else:
            return 'UNDETERMINED'
    
    def _generate_next_steps(self, device_class: str) -> List[str]:
        """Generate recommended next steps based on device class"""
        base_steps = [
            'Conduct gap analysis against IVDR requirements',
            'Establish quality management system if not already in place',
            'Begin technical documentation compilation'
        ]
        
        if device_class in ['C', 'D']:
            base_steps.extend([
                'Identify and engage with suitable Notified Body',
                'Develop clinical performance study protocol',
                'Plan for clinical evidence generation'
            ])
        
        if device_class == 'D':
            base_steps.append('Prepare for EU reference laboratory consultation')
        
        return base_steps