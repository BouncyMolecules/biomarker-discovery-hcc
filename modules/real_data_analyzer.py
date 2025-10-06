import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

class RealDataAnalyzer:
    def __init__(self):
        self.analysis_results = {}
    
    def comprehensive_analysis(self, df):
        """Run comprehensive analysis on uploaded dataset"""
        results = {
            'data_quality': self.analyze_data_quality(df),
            'descriptive_stats': self.descriptive_statistics(df),
            'outlier_analysis': self.outlier_detection(df),
            'clinical_patterns': self.clinical_pattern_analysis(df),
            'biomarker_analysis': self.biomarker_analysis(df)
        }
        return results
    
    def analyze_data_quality(self, df):
        """Analyze data quality and completeness"""
        quality_report = {
            'total_patients': len(df),
            'total_columns': len(df.columns),
            'missing_data': {},
            'data_types': {},
            'completeness_score': 0
        }
        
        # Missing data analysis
        missing_percent = (df.isnull().sum() / len(df)) * 100
        quality_report['missing_data'] = missing_percent[missing_percent > 0].to_dict()
        
        # Data types
        quality_report['data_types'] = df.dtypes.astype(str).to_dict()
        
        # Overall completeness score
        completeness = (1 - (df.isnull().sum().sum() / (len(df) * len(df.columns)))) * 100
        quality_report['completeness_score'] = round(completeness, 2)
        
        return quality_report
    
    def descriptive_statistics(self, df):
        """Generate descriptive statistics for numeric columns"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stats_report = {}
        
        for col in numeric_cols:
            if df[col].notna().sum() > 0:  # Only if we have data
                stats_report[col] = {
                    'mean': round(df[col].mean(), 2),
                    'median': round(df[col].median(), 2),
                    'std': round(df[col].std(), 2),
                    'min': round(df[col].min(), 2),
                    'max': round(df[col].max(), 2),
                    'missing': df[col].isnull().sum(),
                    'outliers': self.detect_outliers_iqr(df, col)
                }
        
        return stats_report
    
    def detect_outliers_iqr(self, df, column):
        """Detect outliers using IQR method"""
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        return len(outliers)
    
    def outlier_detection(self, df):
        """Comprehensive outlier detection"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_report = {}
        
        for col in numeric_cols:
            if df[col].notna().sum() > 10:  # Need enough data
                outliers = self.detect_outliers_iqr(df, col)
                outlier_percentage = (outliers / len(df)) * 100
                
                outlier_report[col] = {
                    'outlier_count': outliers,
                    'outlier_percentage': round(outlier_percentage, 2),
                    'suggested_action': self.suggest_outlier_action(outlier_percentage)
                }
        
        return outlier_report
    
    def suggest_outlier_action(self, outlier_percentage):
        """Suggest actions for handling outliers"""
        if outlier_percentage < 5:
            return "Minor issue - consider keeping outliers"
        elif outlier_percentage < 15:
            return "Moderate issue - consider winsorizing or transformation"
        else:
            return "Major issue - investigate data quality or use robust statistics"
    
    def clinical_pattern_analysis(self, df):
        """Analyze clinical patterns in the data"""
        patterns = {}
        
        # Stage distribution if available
        if 'tumor_stage' in df.columns:
            stage_dist = df['tumor_stage'].value_counts()
            patterns['stage_distribution'] = stage_dist.to_dict()
        
        # Age distribution insights
        if 'age' in df.columns:
            age_stats = {
                'young_patients': len(df[df['age'] < 50]),
                'elderly_patients': len(df[df['age'] > 70]),
                'age_groups': pd.cut(df['age'], bins=[0, 50, 65, 80, 100]).value_counts().to_dict()
            }
            patterns['age_analysis'] = age_stats
        
        return patterns
    
    def biomarker_analysis(self, df):
        """Specialized analysis for biomarker data"""
        biomarkers = [col for col in ['afp', 'TERT', 'CTNNB1', 'TP53', 'MET', 'VEGFA'] 
                     if col in df.columns]
        biomarker_report = {}
        
        for biomarker in biomarkers:
            if df[biomarker].notna().sum() > 5:
                values = df[biomarker].dropna()
                
                biomarker_report[biomarker] = {
                    'sample_size': len(values),
                    'detection_rate': round((len(values) / len(df)) * 100, 2),
                    'value_range': [round(values.min(), 2), round(values.max(), 2)],
                    'clinical_interpretation': self.interpret_biomarker(biomarker, values)
                }
        
        return biomarker_report
    
    def interpret_biomarker(self, biomarker, values):
        """Provide clinical interpretation of biomarker values"""
        interpretations = {
            'afp': "AFP > 400 ng/mL suggests HCC, > 1000 ng/mL indicates advanced disease",
            'TERT': "TERT promoter mutations present in ~60% of HCC cases",
            'CTNNB1': "CTNNB1 mutations indicate Wnt pathway activation (~30% of HCC)",
            'TP53': "TP53 mutations associated with poor prognosis, often late event",
            'MET': "MET overexpression linked to invasion and metastasis",
            'VEGFA': "High VEGFA suggests angiogenesis, potential target for anti-angiogenic therapy"
        }
        
        base_interpretation = interpretations.get(biomarker, "Biomarker under investigation for HCC")
        
        # Add data-specific insights for AFP
        if biomarker == 'afp' and len(values) > 0:
            high_afp = len(values[values > 400])
            if high_afp > 0:
                base_interpretation += f". {high_afp} patients ({high_afp/len(values)*100:.1f}%) have AFP > 400"
        
        return base_interpretation