import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import io
from typing import Dict, Any

class HCCExplorer:
    def __init__(self):
        self.learning_points = []
    
    def load_sample_data(self):
        """Create simulated HCC (Liver Cancer) data with realistic features"""
        np.random.seed(42)
        
        n_patients = 200
        data = {
            'patient_id': [f'HCC-{i:03d}' for i in range(n_patients)],
            'age': np.random.normal(65, 10, n_patients),
            'gender': np.random.choice(['Male', 'Female'], n_patients, p=[0.7, 0.3]),
            'etiology': np.random.choice(['HBV', 'HCV', 'Alcohol', 'NASH', 'Cryptogenic'], n_patients),
            'cirrhosis': np.random.choice([True, False], n_patients, p=[0.8, 0.2]),
            'child_pugh_class': np.random.choice(['A', 'B', 'C'], n_patients, p=[0.5, 0.3, 0.2]),
            'tumor_stage': np.random.choice(['Early', 'Intermediate', 'Advanced'], n_patients, p=[0.3, 0.4, 0.3]),
            'tumor_size_cm': np.random.uniform(1, 15, n_patients),
            'tumor_number': np.random.poisson(2, n_patients) + 1,
            'vascular_invasion': np.random.choice([True, False], n_patients, p=[0.4, 0.6]),
            'survival_days': np.random.exponential(800, n_patients),
            'event_occurred': np.random.choice([0, 1], n_patients, p=[0.4, 0.6])
        }
        
        # Liver function tests
        data['alt'] = np.random.lognormal(3.5, 0.8, n_patients)
        data['ast'] = np.random.lognormal(3.6, 0.7, n_patients)
        data['alp'] = np.random.lognormal(4.5, 0.5, n_patients)
        data['bilirubin'] = np.random.lognormal(1.2, 0.6, n_patients)
        data['albumin'] = np.random.normal(3.5, 0.8, n_patients)
        data['platelets'] = np.random.normal(150, 60, n_patients)
        data['afp'] = np.random.lognormal(2, 1.5, n_patients)
        
        # HCC-specific genomic markers
        hcc_genes = ['TERT', 'CTNNB1', 'TP53', 'AXIN1', 'ARID1A', 'CDKN2A', 'MET', 'VEGFA']
        
        for gene in hcc_genes:
            base_expression = np.random.normal(10, 3, n_patients)
            
            if gene == 'TERT':
                stage_effect = (data['tumor_stage'] == 'Advanced') * np.random.normal(3, 1, n_patients)
            elif gene == 'CTNNB1':
                stage_effect = (data['tumor_stage'] == 'Intermediate') * np.random.normal(2, 1, n_patients)
            elif gene == 'TP53':
                stage_effect = (data['tumor_stage'] == 'Advanced') * np.random.normal(-2, 1, n_patients)
            elif gene in ['MET', 'VEGFA']:
                stage_effect = (data['vascular_invasion'] == True) * np.random.normal(2.5, 1, n_patients)
            else:
                stage_effect = 0
                
            data[gene] = base_expression + stage_effect
        
        df = pd.DataFrame(data)
        
        # Add AFP categorization
        df['afp_category'] = pd.cut(df['afp'], 
                                  bins=[0, 20, 400, np.inf], 
                                  labels=['Normal', 'Elevated', 'Very High'])
        
        self.learning_points.append({
            'concept': 'HCC Clinical Features',
            'explanation': 'Liver cancer has unique risk factors: viral hepatitis, cirrhosis, and specific genomic alterations',
            'key_biomarkers': ['AFP (screening)', 'TERT (early driver)', 'CTNNB1 (Wnt pathway)']
        })
        
        return df
    
    def create_etiology_plot(self, data):
        fig = px.sunburst(
            data, 
            path=['etiology', 'tumor_stage'],
            title='HCC Etiology and Stage Distribution'
        )
        return fig
    
    def create_afp_analysis_plot(self, data):
        fig = px.box(
            data, 
            x='tumor_stage', 
            y='afp', 
            color='vascular_invasion',
            title='AFP Levels by Tumor Stage and Vascular Invasion'
        )
        return fig
    
    def create_liver_function_heatmap(self, data):
        liver_tests = ['alt', 'ast', 'alp', 'bilirubin', 'albumin', 'platelets', 'afp']
        stage_means = data.groupby('tumor_stage')[liver_tests].mean()
        
        fig = px.imshow(
            stage_means.T,
            title='Average Liver Function Tests by Tumor Stage',
            labels=dict(x="Tumor Stage", y="Test", color="Value"),
            aspect="auto"
        )
        return fig
    
    def analyze_biomarker(self, data, biomarker):
        """Analyze biomarker patterns across HCC stages"""
        early = data[data['tumor_stage'] == 'Early'][biomarker]
        intermediate = data[data['tumor_stage'] == 'Intermediate'][biomarker]
        advanced = data[data['tumor_stage'] == 'Advanced'][biomarker]
        
        return {
            'biomarker': biomarker,
            'mean_early': round(early.mean(), 2),
            'mean_intermediate': round(intermediate.mean(), 2),
            'mean_advanced': round(advanced.mean(), 2),
            'trend': 'Increasing' if advanced.mean() > early.mean() else 'Decreasing',
            'clinical_relevance': self.get_clinical_relevance(biomarker)
        }
    
    def get_clinical_relevance(self, biomarker):
        """Provide clinical context for each biomarker"""
        relevance = {
            'afp': 'Primary HCC screening biomarker, >400 ng/mL suggests HCC',
            'TERT': 'Telomerase reverse transcriptase, promoter mutations in 60% of HCC',
            'CTNNB1': 'Wnt pathway activator, mutated in 20-30% of HCC',
            'TP53': 'Tumor suppressor, mutated in advanced HCC',
            'MET': 'Receptor tyrosine kinase, involved in invasion and metastasis',
            'VEGFA': 'Angiogenesis factor, target for sorafenib therapy',
            'alt': 'Liver enzyme, indicates hepatocellular injury',
            'ast': 'Liver enzyme, elevated in various liver diseases'
        }
        return relevance.get(biomarker, 'Under investigation for HCC')

    # NEW METHODS FOR REAL DATA ANALYSIS
    
    def validate_uploaded_data(self, df):
        """Validate uploaded dataset and provide feedback"""
        validation_results = {
            'is_valid': True,
            'warnings': [],
            'errors': [],
            'suggestions': []
        }
        
        # Check for required columns
        required_columns = ['patient_id', 'tumor_stage']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            validation_results['errors'].append(f"Missing required columns: {missing_columns}")
            validation_results['is_valid'] = False
        
        # Check for numeric columns that should be numeric
        numeric_columns = ['age', 'tumor_size_cm', 'afp', 'alt', 'ast']
        for col in numeric_columns:
            if col in df.columns:
                try:
                    pd.to_numeric(df[col])
                except:
                    validation_results['warnings'].append(f"Column '{col}' contains non-numeric values")
        
        # Check for missing values
        missing_data = df.isnull().sum()
        high_missing = missing_data[missing_data > len(df) * 0.5]  # >50% missing
        if not high_missing.empty:
            validation_results['warnings'].append(f"High missing values in: {list(high_missing.index)}")
        
        # Data quality suggestions
        if 'afp' in df.columns:
            if df['afp'].max() > 10000:
                validation_results['suggestions'].append("Consider log-transforming AFP values (high range detected)")
        
        return validation_results
    
    def analyze_real_data(self, df):
        """Perform comprehensive analysis on real uploaded data"""
        analysis_results = {
            'summary_stats': {},
            'biomarker_correlations': {},
            'data_quality': {},
            'clinical_insights': {}
        }
        
        # Basic summary statistics
        if 'age' in df.columns:
            analysis_results['summary_stats']['age'] = {
                'mean': df['age'].mean(),
                'std': df['age'].std(),
                'range': [df['age'].min(), df['age'].max()]
            }
        
        # Tumor stage distribution
        if 'tumor_stage' in df.columns:
            stage_counts = df['tumor_stage'].value_counts()
            analysis_results['clinical_insights']['stage_distribution'] = stage_counts.to_dict()
        
        # Biomarker analysis
        biomarker_columns = [col for col in ['afp', 'TERT', 'CTNNB1', 'TP53', 'MET', 'VEGFA'] 
                           if col in df.columns]
        
        for biomarker in biomarker_columns:
            if biomarker in df.columns:
                analysis_results['biomarker_correlations'][biomarker] = {
                    'mean': df[biomarker].mean(),
                    'std': df[biomarker].std(),
                    'missing_percentage': (df[biomarker].isnull().sum() / len(df)) * 100
                }
        
        # Correlation with tumor stage if available
        if 'tumor_stage' in df.columns and 'afp' in df.columns:
            try:
                stage_afp_means = df.groupby('tumor_stage')['afp'].mean()
                analysis_results['clinical_insights']['afp_by_stage'] = stage_afp_means.to_dict()
            except:
                pass
        
        return analysis_results
    
    def create_real_data_visualizations(self, df):
        """Create visualizations for real uploaded data"""
        plots = {}
        
        # Tumor stage distribution
        if 'tumor_stage' in df.columns:
            stage_counts = df['tumor_stage'].value_counts()
            plots['stage_distribution'] = px.bar(
                x=stage_counts.index, 
                y=stage_counts.values,
                title='Tumor Stage Distribution in Uploaded Data',
                labels={'x': 'Tumor Stage', 'y': 'Number of Patients'}
            )
        
        # AFP distribution
        if 'afp' in df.columns:
            # Handle outliers for better visualization
            afp_clean = df['afp'].dropna()
            if len(afp_clean) > 0:
                # Use log scale if values are very high
                if afp_clean.max() > 1000:
                    afp_clean = np.log1p(afp_clean)  # log(1+x) to handle zeros
                    title_suffix = " (Log Scale)"
                else:
                    title_suffix = ""
                
                plots['afp_distribution'] = px.histogram(
                    x=afp_clean,
                    title=f'AFP Distribution{title_suffix}',
                    labels={'x': 'AFP Level', 'y': 'Frequency'}
                )
        
        # Correlation heatmap if multiple biomarkers available
        biomarker_cols = [col for col in ['afp', 'TERT', 'CTNNB1', 'TP53', 'alt', 'ast'] 
                         if col in df.columns and df[col].notna().sum() > 10]
        
        if len(biomarker_cols) >= 3:
            try:
                corr_matrix = df[biomarker_cols].corr()
                plots['correlation_heatmap'] = px.imshow(
                    corr_matrix,
                    title='Biomarker Correlation Matrix',
                    aspect='auto',
                    color_continuous_scale='RdBu_r'
                )
            except:
                pass
        
        # Age distribution if available
        if 'age' in df.columns:
            plots['age_distribution'] = px.histogram(
                df, x='age',
                title='Patient Age Distribution',
                labels={'x': 'Age', 'y': 'Count'}
            )
        
        return plots
    
    def detect_outliers(self, df, column):
        """Detect outliers using IQR method"""
        if column not in df.columns:
            return []
        
        Q1 = df[column].quantile(0.25)
        Q3 = df[column].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
        return outliers[column].tolist()
    
    def generate_data_quality_report(self, df):
        """Generate comprehensive data quality report"""
        report = {
            'basic_info': {
                'num_patients': len(df),
                'num_variables': len(df.columns),
                'memory_usage': df.memory_usage(deep=True).sum() / 1024**2  # MB
            },
            'missing_data': {},
            'data_types': {},
            'unique_values': {}
        }
        
        # Missing data analysis
        missing_stats = df.isnull().sum()
        report['missing_data'] = {
            'total_missing': missing_stats.sum(),
            'missing_percentage': (missing_stats.sum() / (len(df) * len(df.columns))) * 100,
            'columns_with_missing': missing_stats[missing_stats > 0].to_dict()
        }
        
        # Data types
        report['data_types'] = df.dtypes.astype(str).to_dict()
        
        # Unique values for categorical columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            report['unique_values'][col] = {
                'count': df[col].nunique(),
                'values': df[col].value_counts().head(10).to_dict()  # Top 10 values
            }
        
        return report
    
    def suggest_data_cleaning(self, df):
        """Suggest data cleaning steps based on data quality"""
        suggestions = []
        
        # Check for duplicate patient IDs
        if 'patient_id' in df.columns:
            duplicates = df['patient_id'].duplicated().sum()
            if duplicates > 0:
                suggestions.append(f"Remove {duplicates} duplicate patient IDs")
        
        # Check for implausible values
        if 'age' in df.columns:
            implausible_ages = df[(df['age'] < 18) | (df['age'] > 100)]
            if len(implausible_ages) > 0:
                suggestions.append(f"Review {len(implausible_ages)} implausible age values")
        
        if 'afp' in df.columns:
            negative_afp = df[df['afp'] < 0]
            if len(negative_afp) > 0:
                suggestions.append(f"Fix {len(negative_afp)} negative AFP values")
        
        # Suggest normalization for highly skewed data
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df[col].notna().sum() > 10:
                skewness = df[col].skew()
                if abs(skewness) > 2:  # Highly skewed
                    suggestions.append(f"Consider log-transforming '{col}' (skewness: {skewness:.2f})")
        
        return suggestions