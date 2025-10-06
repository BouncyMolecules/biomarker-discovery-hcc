import sys
import os
# Add the current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from modules.data_loader import HCCExplorer
from modules.learning_biology import BiologyLessons
from modules.real_data_analyzer import RealDataAnalyzer
from modules.survival_analyzer import SurvivalAnalyzer
from modules.ml_predictor import AdvancedMLPredictor
from modules.clinical_validator import EuropeanClinicalValidator
def main():
    st.set_page_config(
        page_title="Clinical HCC Biomarker Discovery Platform", 
        page_icon="🔬", 
        layout="wide"
    )
    
    st.title("🔬 Clinical HCC Biomarker Discovery Platform")
    st.markdown("### Production-ready tool for liver cancer research and clinical decision support")
    
    # Initialize session state for data persistence
    if 'uploaded_data' not in st.session_state:
        st.session_state.uploaded_data = None
    if 'ml_predictor' not in st.session_state:
        st.session_state.ml_predictor = None
    if 'ml_models' not in st.session_state:
        st.session_state.ml_models = {}
    
    # Updated tabs with all new features
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
        "📊 HCC Data Explorer", 
        "🧬 Liver Cancer Biology", 
        "📈 Real Data Analysis",
        "📊 Survival Analysis",
        "🤖 ML Predictions", 
        "🏛️ EU Regulatory",
        "🔄 Project Roadmap",
        "🚀 Get Started"
    ])
    
    with tab1:
        build_data_explorer()
    
    with tab2:
        show_biology_lessons()
    
    with tab3:
        build_real_data_analyzer()
    
    with tab4:
        build_survival_analysis()
    
    with tab5:
        build_ml_predictions()
    
    with tab6:
        build_eu_regulatory_compliance()
    
    with tab7:
        show_roadmap()
        
    with tab8:
        show_get_started()

def build_data_explorer():
    st.header("📊 HCC Data Explorer")
    
    explorer = HCCExplorer()
    data = explorer.load_sample_data()
    
    st.write("**Liver Cancer (HCC) Clinical Dataset:**")
    st.dataframe(data.head())
    
    # HCC-specific statistics
    st.subheader("HCC Cohort Overview")
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Patients", len(data))
    with col2:
        st.metric("Avg Age", f"{data['age'].mean():.1f} yrs")
    with col3:
        st.metric("Cirrhosis", f"{data['cirrhosis'].sum()} ({data['cirrhosis'].mean()*100:.0f}%)")
    with col4:
        st.metric("Vascular Invasion", f"{data['vascular_invasion'].sum()} ({data['vascular_invasion'].mean()*100:.0f}%)")
    
    # HCC-specific visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.plotly_chart(explorer.create_etiology_plot(data), use_container_width=True)
    
    with col2:
        st.plotly_chart(explorer.create_afp_analysis_plot(data), use_container_width=True)
    
    # Liver function heatmap
    st.subheader("Liver Function Patterns")
    st.plotly_chart(explorer.create_liver_function_heatmap(data), use_container_width=True)
    
    # Biomarker explorer
    st.subheader("Biomarker Analysis")
    biomarkers = ['afp', 'TERT', 'CTNNB1', 'TP53', 'MET', 'VEGFA']
    selected_biomarker = st.selectbox("Select Biomarker to Analyze:", biomarkers)
    
    if selected_biomarker:
        biomarker_stats = explorer.analyze_biomarker(data, selected_biomarker)
        
        st.write(f"**{selected_biomarker} Analysis:**")
        st.json(biomarker_stats)

def show_biology_lessons():
    st.header("🧬 Liver Cancer Biology")
    
    lessons = BiologyLessons()
    
    with st.expander("🎯 HCC Introduction"):
        hcc_info = lessons.hcc_introduction()
        st.write(f"**{hcc_info['title']}**")
        
        st.subheader("Epidemiology:")
        for point in hcc_info['epidemiology']:
            st.write(f"- {point}")
            
        st.subheader("Risk Factors:")
        for factor in hcc_info['risk_factors']:
            st.write(f"- {factor}")
            
        st.subheader("Clinical Staging:")
        for stage in hcc_info['clinical_staging']:
            st.write(f"- {stage}")
    
    with st.expander("🔬 HCC Biomarkers"):
        biomarker_info = lessons.hcc_biomarkers()
        st.write(f"**{biomarker_info['title']}**")
        
        st.subheader("Established Biomarkers:")
        for biomarker in biomarker_info['established_biomarkers']:
            st.write(f"- {biomarker}")
            
        st.subheader("Emerging Biomarkers:")
        for biomarker in biomarker_info['emerging_biomarkers']:
            st.write(f"- {biomarker}")
            
        st.subheader("Genomic Landscape:")
        for genomic in biomarker_info['genomic_landscape']:
            st.write(f"- {genomic}")
    
    with st.expander("🧪 Multi-omics Approach"):
        omics_info = lessons.multi_omics_intro()
        st.write(f"**{omics_info['title']}**")
        
        st.subheader("Data Types:")
        for concept in omics_info['concepts']:
            st.write(f"- {concept}")
            
        st.subheader("Public Databases:")
        for dataset in omics_info['datasets']:
            st.write(f"- {dataset}")

def build_real_data_analyzer():
    st.header("📈 Real Data Analysis")
    st.markdown("Upload your own HCC dataset and get instant analysis with clinical insights")
    
    # File upload section
    uploaded_file = st.file_uploader(
        "Upload your HCC dataset (CSV format)", 
        type=['csv'],
        help="Expected columns: patient_id, tumor_stage, age, afp, and other clinical/genomic data"
    )
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            df = pd.read_csv(uploaded_file)
            st.success(f"✅ Successfully loaded dataset with {len(df)} patients and {len(df.columns)} variables")
            
            # Store in session state for other tabs
            st.session_state.uploaded_data = df
            
            # Initialize analyzers
            explorer = HCCExplorer()
            analyzer = RealDataAnalyzer()
            
            # Data validation
            with st.spinner("Validating data quality..."):
                validation = explorer.validate_uploaded_data(df)
            
            # Show validation results
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Data Validation Results")
                
                if validation['is_valid']:
                    st.success("✅ Data format is valid")
                else:
                    st.error("❌ Data format issues detected")
                
                if validation['errors']:
                    st.error("**Errors:**")
                    for error in validation['errors']:
                        st.write(f"- {error}")
                
                if validation['warnings']:
                    st.warning("**Warnings:**")
                    for warning in validation['warnings']:
                        st.write(f"- {warning}")
                
                if validation['suggestions']:
                    st.info("**Suggestions:**")
                    for suggestion in validation['suggestions']:
                        st.write(f"- {suggestion}")
            
            with col2:
                st.subheader("Dataset Preview")
                st.dataframe(df.head(10))
                st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
            
            # Comprehensive analysis
            if validation['is_valid'] or st.button("Run Analysis Anyway (Despite Warnings)"):
                with st.spinner("Running comprehensive analysis..."):
                    analysis_results = analyzer.comprehensive_analysis(df)
                    visualizations = explorer.create_real_data_visualizations(df)
                
                # Display analysis results
                st.header("Comprehensive Analysis Results")
                
                # Data Quality Section
                with st.expander("📊 Data Quality Report", expanded=True):
                    quality = analysis_results['data_quality']
                    st.write(f"**Completeness Score:** {quality['completeness_score']}%")
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total Patients", quality['total_patients'])
                    with col2:
                        st.metric("Total Variables", quality['total_columns'])
                    with col3:
                        missing_cols = len(quality['missing_data'])
                        st.metric("Columns with Missing Data", missing_cols)
                    
                    # Show missing data details
                    if quality['missing_data']:
                        st.subheader("Missing Data Details:")
                        missing_df = pd.DataFrame.from_dict(quality['missing_data'], orient='index', columns=['Missing %'])
                        st.dataframe(missing_df)
                
                # Descriptive Statistics
                with st.expander("📈 Descriptive Statistics"):
                    stats = analysis_results['descriptive_stats']
                    if stats:
                        for variable, stat_info in stats.items():
                            st.subheader(f"Variable: {variable}")
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Mean", f"{stat_info['mean']:.2f}")
                            with col2:
                                st.metric("Median", f"{stat_info['median']:.2f}")
                            with col3:
                                st.metric("Std Dev", f"{stat_info['std']:.2f}")
                            with col4:
                                st.metric("Missing", stat_info['missing'])
                    else:
                        st.info("No numeric columns found for descriptive statistics")
                
                # Outlier Analysis
                with st.expander("🔍 Outlier Detection"):
                    outliers = analysis_results['outlier_analysis']
                    if outliers:
                        for variable, outlier_info in outliers.items():
                            st.write(f"**{variable}:** {outlier_info['outlier_count']} outliers ({outlier_info['outlier_percentage']}%)")
                            st.write(f"*Suggestion:* {outlier_info['suggested_action']}")
                    else:
                        st.info("No numeric columns with sufficient data for outlier analysis")
                
                # Clinical Patterns
                with st.expander("🏥 Clinical Patterns"):
                    patterns = analysis_results['clinical_patterns']
                    if 'stage_distribution' in patterns:
                        st.subheader("Tumor Stage Distribution")
                        for stage, count in patterns['stage_distribution'].items():
                            st.write(f"- {stage}: {count} patients")
                    
                    if 'age_analysis' in patterns:
                        age_info = patterns['age_analysis']
                        st.subheader("Age Distribution")
                        st.write(f"- Young patients (<50): {age_info['young_patients']}")
                        st.write(f"- Elderly patients (>70): {age_info['elderly_patients']}")
                
                # Biomarker Analysis
                with st.expander("🧬 Biomarker Insights"):
                    biomarkers = analysis_results['biomarker_analysis']
                    if biomarkers:
                        for biomarker, info in biomarkers.items():
                            st.subheader(biomarker)
                            st.write(f"**Detection Rate:** {info['detection_rate']}%")
                            st.write(f"**Value Range:** {info['value_range'][0]} to {info['value_range'][1]}")
                            st.write(f"**Clinical Insight:** {info['clinical_interpretation']}")
                    else:
                        st.info("No common biomarkers found in the dataset")
                
                # Visualizations
                with st.expander("📊 Interactive Visualizations"):
                    if visualizations:
                        for plot_name, plot in visualizations.items():
                            st.plotly_chart(plot, use_container_width=True)
                    else:
                        st.info("No suitable data found for visualizations")
                
                # Data Download with insights
                st.header("Export Analysis")
                
                # Create analysis summary
                summary_data = []
                for analysis_type, findings in analysis_results.items():
                    summary_data.append({
                        'Analysis_Type': analysis_type,
                        'Findings_Count': len(findings),
                        'Key_Metrics': str(list(findings.keys())[:3])  # First 3 keys as example
                    })
                summary_df = pd.DataFrame(summary_data)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        label="Download Analysis Summary (CSV)",
                        data=summary_df.to_csv(index=False),
                        file_name="hcc_analysis_summary.csv",
                        mime="text/csv"
                    )
                
                with col2:
                    st.download_button(
                        label="Download Processed Data (CSV)",
                        data=df.to_csv(index=False),
                        file_name="processed_hcc_data.csv",
                        mime="text/csv"
                    )
        
        except Exception as e:
            st.error(f"Error processing file: {str(e)}")
            st.info("💡 **Tips for successful upload:**")
            st.write("- Ensure file is in CSV format")
            st.write("- Include 'patient_id' and 'tumor_stage' columns")
            st.write("- Check for consistent data types in each column")
            st.write("- Remove special characters from column names")
    
    else:
        # Show example and instructions when no file is uploaded
        st.info("👆 Upload a CSV file to get started with real data analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Expected Data Format")
            st.write("""
            **Minimum Required Columns:**
            - `patient_id`: Unique patient identifier
            - `tumor_stage`: Early/Intermediate/Advanced or similar
            
            **Recommended Clinical Columns:**
            - `age`: Patient age
            - `gender`: Male/Female
            - `etiology`: HBV/HCV/Alcohol/NASH/etc
            - `cirrhosis`: True/False
            - `afp`: Alpha-fetoprotein level
            
            **Genomic Columns (Optional):**
            - `TERT`, `CTNNB1`, `TP53`, etc.
            """)
        
        with col2:
            st.subheader("Example Dataset")
            example_data = {
                'patient_id': ['HCC-001', 'HCC-002', 'HCC-003'],
                'tumor_stage': ['Early', 'Intermediate', 'Advanced'],
                'age': [58, 67, 72],
                'gender': ['Male', 'Female', 'Male'],
                'afp': [45.2, 280.5, 1250.8],
                'cirrhosis': [True, True, False]
            }
            example_df = pd.DataFrame(example_data)
            st.dataframe(example_df)
            
            # Download example template
            csv = example_df.to_csv(index=False)
            st.download_button(
                label="Download Example Template",
                data=csv,
                file_name="hcc_data_template.csv",
                mime="text/csv"
            )

def build_survival_analysis():
    st.header("📊 Survival Analysis")
    
    # Check if we have uploaded data
    if st.session_state.uploaded_data is None:
        st.info("📁 Please upload a dataset with survival data in the Real Data Analysis tab first")
        st.info("""
        **Required columns for survival analysis:**
        - `survival_days`: Number of days until event or censoring
        - `event_occurred`: 1 if event occurred, 0 if censored
        """)
        
        # Show sample data structure
        st.subheader("Sample Survival Data Structure")
        sample_data = pd.DataFrame({
            'patient_id': ['HCC-001', 'HCC-002', 'HCC-003', 'HCC-004'],
            'tumor_stage': ['Early', 'Advanced', 'Intermediate', 'Early'],
            'survival_days': [1200, 450, 800, 1500],
            'event_occurred': [1, 1, 0, 0],
            'age': [58, 72, 65, 61],
            'afp': [45.2, 1250.8, 280.5, 32.1]
        })
        st.dataframe(sample_data)
        return
    
    data = st.session_state.uploaded_data
    
    # Check for required columns
    required_cols = ['survival_days', 'event_occurred']
    if not all(col in data.columns for col in required_cols):
        st.error("❌ Survival analysis requires 'survival_days' and 'event_occurred' columns")
        st.info("""
        **Please ensure your dataset includes:**
        - `survival_days`: Number of days until event or censoring
        - `event_occurred`: 1 if event occurred, 0 if censored
        """)
        return
    
    analyzer = SurvivalAnalyzer()
    
    # Group selection for survival analysis
    st.subheader("Survival Analysis Settings")
    group_options = [None] + [col for col in data.columns if data[col].nunique() <= 10 and col != 'patient_id']
    selected_group = st.selectbox("Group by (optional):", group_options, help="Compare survival between groups (e.g., tumor stage, treatment)")
    
    if st.button("Run Survival Analysis"):
        with st.spinner("Analyzing survival patterns..."):
            survival_results = analyzer.kaplan_meier_analysis(
                data, 
                'survival_days', 
                'event_occurred', 
                selected_group
            )
            
            # Display survival plot
            st.subheader("Kaplan-Meier Survival Curves")
            st.plotly_chart(
                analyzer.create_survival_plot(survival_results), 
                use_container_width=True
            )
            
            # Display survival statistics
            st.subheader("Survival Statistics")
            stats_col1, stats_col2 = st.columns(2)
            
            with stats_col1:
                for group, stats in survival_results.items():
                    with st.expander(f"**{group}**"):
                        st.write(f"**Median Survival:** {stats['median_survival']:.1f} days")
                        st.write(f"**Patients at risk:** {len(data[data[selected_group] == group]) if selected_group else len(data)}")
            
            with stats_col2:
                st.info("""
                **Interpretation Guide:**
                - **Median Survival**: Time when 50% of patients have experienced the event
                - **Censored**: Patients lost to follow-up or study ended
                - **Confidence Interval**: Uncertainty around survival estimates
                """)
            
            # Cox regression if multiple groups
            if selected_group and data[selected_group].nunique() > 1:
                st.subheader("Cox Proportional Hazards Analysis")
                try:
                    # Select appropriate covariates
                    potential_covariates = [selected_group, 'age', 'afp', 'tumor_size_cm']
                    covariates = [c for c in potential_covariates if c in data.columns]
                    
                    cox_results = analyzer.cox_regression_analysis(
                        data, 'survival_days', 'event_occurred', covariates
                    )
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Hazard Ratios:**")
                        hazard_df = pd.DataFrame({
                            'Variable': cox_results['hazard_ratios'].index,
                            'Hazard Ratio': cox_results['hazard_ratios'].values
                        })
                        st.dataframe(hazard_df)
                    
                    with col2:
                        st.write("**Model Performance:**")
                        st.metric("Concordance Index", f"{cox_results['concordance_index']:.3f}")
                        st.info("""
                        **Hazard Ratio Interpretation:**
                        - **HR > 1**: Increased risk of event
                        - **HR < 1**: Decreased risk of event  
                        - **HR = 1**: No effect on risk
                        """)
                        
                except Exception as e:
                    st.warning(f"⚠️ Cox regression could not be performed: {str(e)}")
                    st.info("This may be due to insufficient data or perfect separation in groups")

def build_ml_predictions():
    st.header("🤖 Machine Learning Predictions")
    
    if st.session_state.uploaded_data is None:
        st.info("📁 Please upload a dataset in the Real Data Analysis tab first")
        return
    
    data = st.session_state.uploaded_data
    
    # NEW ML SECTION - Enhanced model selection and training
    st.subheader("🧠 Advanced ML Model Training")
    
    # Model selection
    col1, col2 = st.columns(2)
    
    with col1:
        model_type = st.selectbox(
            "Select Model Type",
            ["Random Forest", "XGBoost", "Logistic Regression", "SVM", "Neural Network"],
            help="Choose the machine learning algorithm"
        )
    
    with col2:
        target_variable = st.selectbox(
            "Select Target Variable",
            [col for col in data.columns if data[col].nunique() <= 10 and col != 'patient_id'],
            help="Variable you want to predict"
        )
    
    # Feature selection
    available_features = [col for col in data.columns if col not in ['patient_id', target_variable]]
    selected_features = st.multiselect(
        "Select features for model training:",
        available_features,
        default=available_features[:5] if available_features else []
    )
    
    if not selected_features:
        st.warning("Please select at least one feature for model training")
        return
    
    # Advanced training options
    with st.expander("⚙️ Advanced Training Options"):
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Set Size (%)", 10, 40, 20)
            cv_folds = st.slider("Cross-Validation Folds", 3, 10, 5)
        
        with col2:
            hyperparameter_tuning = st.checkbox("Enable Hyperparameter Tuning", value=True)
            balance_data = st.checkbox("Balance Class Weights", value=True)
    
    if st.button("🚀 Train Advanced Model"):
        with st.spinner("Training advanced machine learning model..."):
            predictor = MLPredictor()
            
            # Train the model with advanced options
            ml_results = predictor.train_advanced_model(
                data, 
                features=selected_features,
                target=target_variable,
                model_type=model_type,
                test_size=test_size/100,
                cv_folds=cv_folds,
                hyperparameter_tuning=hyperparameter_tuning,
                balance_data=balance_data
            )
            
            # Store model in session state
            st.session_state.ml_predictor = predictor
            st.session_state.ml_models[model_type] = ml_results
            
            # Display comprehensive results
            st.subheader("📊 Advanced Model Performance")
            
            # Performance metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("AUC-ROC", f"{ml_results['auc_roc']:.3f}")
            with col2:
                cv_mean = ml_results['cv_scores'].mean()
                st.metric("Cross-Validation", f"{cv_mean:.3f}")
            with col3:
                accuracy = ml_results['classification_report']['accuracy']
                st.metric("Accuracy", f"{accuracy:.3f}")
            with col4:
                precision = ml_results['classification_report']['weighted avg']['precision']
                st.metric("Precision", f"{precision:.3f}")
            
            # Feature importance
            st.subheader("🔍 Feature Importance")
            if 'feature_importance' in ml_results:
                st.plotly_chart(
                    predictor.create_feature_importance_plot(ml_results['feature_importance']),
                    use_container_width=True
                )
            
            # Model comparison (if multiple models trained)
            if len(st.session_state.ml_models) > 1:
                st.subheader("📈 Model Comparison")
                comparison_df = predictor.compare_models(st.session_state.ml_models)
                st.dataframe(comparison_df)
            
            # Detailed performance metrics
            with st.expander("📋 Detailed Performance Report"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("**Classification Report:**")
                    st.json(ml_results['classification_report'])
                
                with col2:
                    st.write("**Confusion Matrix:**")
                    st.write(ml_results['confusion_matrix'])
            
            # Model deployment options
            st.subheader("🚀 Model Deployment")
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("💾 Save Model"):
                    model_path = predictor.save_model(f"{model_type}_{target_variable}_model.pkl")
                    st.success(f"Model saved to: {model_path}")
            
            with col2:
                if st.button("📊 Generate Deployment Report"):
                    report = predictor.generate_deployment_report(ml_results, model_type, target_variable)
                    st.download_button(
                        label="📥 Download Deployment Report",
                        data=report,
                        file_name=f"deployment_report_{model_type}.txt",
                        mime="text/plain"
                    )
    
    # Individual patient prediction (existing functionality enhanced)
    if 'ml_predictor' in st.session_state and st.session_state.ml_models:
        st.subheader("🎯 Individual Patient Prediction")
        
        with st.form("patient_prediction"):
            st.write("Enter patient clinical data for prediction:")
            
            col1, col2 = st.columns(2)
            patient_data = {}
            
            # Dynamically create input fields based on selected features
            with col1:
                for i, feature in enumerate(selected_features[:len(selected_features)//2]):
                    if data[feature].dtype in ['int64', 'float64']:
                        patient_data[feature] = st.number_input(
                            f"{feature}", 
                            value=float(data[feature].mean()),
                            step=0.1
                        )
                    else:
                        unique_vals = data[feature].unique()
                        patient_data[feature] = st.selectbox(f"{feature}", unique_vals)
            
            with col2:
                for i, feature in enumerate(selected_features[len(selected_features)//2:]):
                    if data[feature].dtype in ['int64', 'float64']:
                        patient_data[feature] = st.number_input(
                            f"{feature}", 
                            value=float(data[feature].mean()),
                            step=0.1
                        )
                    else:
                        unique_vals = data[feature].unique()
                        patient_data[feature] = st.selectbox(f"{feature}", unique_vals)
            
            predict_button = st.form_submit_button("Predict")
            
            if predict_button:
                # Create DataFrame with all required features
                prediction_input = {}
                for feature in selected_features:
                    prediction_input[feature] = [patient_data.get(feature, 0)]
                
                prediction_df = pd.DataFrame(prediction_input)
                
                # Get the latest model
                latest_model_type = list(st.session_state.ml_models.keys())[-1]
                latest_results = st.session_state.ml_models[latest_model_type]
                
                prediction = st.session_state.ml_predictor.predict_individual_patient(
                    prediction_df, 
                    latest_results
                )
                
                # Display enhanced results
                st.success(f"**Prediction:** {prediction['predicted_class']}")
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Prediction Confidence", 
                        f"{prediction['confidence']:.3f}",
                        delta=f"{(prediction['confidence'] - 0.5)*100:.1f}% from threshold"
                    )
                
                with col2:
                    if 'probability_advanced' in prediction:
                        st.metric(
                            "Probability of Advanced Stage", 
                            f"{prediction['probability_advanced']:.3f}"
                        )
                
                with col3:
                    st.metric("Model Used", latest_model_type)
                
                # Enhanced interpretation
                if prediction['confidence'] > 0.8:
                    st.success("🟢 High confidence prediction - reliable result")
                elif prediction['confidence'] > 0.6:
                    st.warning("🟡 Moderate confidence - consider additional validation")
                else:
                    st.error("🔴 Low confidence - prediction uncertain")
                
                # Show probability distribution if available
                if 'probabilities' in prediction:
                    with st.expander("📊 Probability Distribution"):
                        prob_df = pd.DataFrame({
                            'Class': list(prediction['probabilities'].keys()),
                            'Probability': list(prediction['probabilities'].values())
                        })
                        fig = px.bar(prob_df, x='Class', y='Probability', 
                                   title="Prediction Probabilities by Class")
                        st.plotly_chart(fig, use_container_width=True)

def build_eu_regulatory_compliance():
    st.header("🏛️ EU Regulatory Compliance (IVDR/MDR)")
    st.markdown("### European In Vitro Diagnostic Regulation 2017/746 Compliance")
    
    validator = EuropeanClinicalValidator()
    
    st.subheader("Biomarker Regulatory Assessment")
    
    with st.expander("📋 About EU IVDR Regulations", expanded=False):
        st.write("""
        **IVDR 2017/746 Key Changes:**
        - Stricter clinical evidence requirements
        - Risk-based classification system (A, B, C, D)
        - Enhanced post-market surveillance
        - Notified body oversight for most devices
        - Full implementation by 2025-2027
        
        **Impact on Biomarkers:**
        - Most cancer biomarkers fall into Class C or D
        - Requires comprehensive clinical performance studies
        - Technical documentation must demonstrate safety and performance
        """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        biomarker_name = st.text_input("Biomarker Name", "HCC Early Detection Panel")
        intended_use = st.selectbox(
            "Intended Use",
            ["screening", "diagnosis", "monitoring", "prognosis", "prediction", "companion_diagnostic"],
            help="How the biomarker will be used clinically"
        )
    
    with col2:
        disease_risk = st.selectbox(
            "Disease Risk Level",
            ["life_threatening", "high_risk", "medium_risk", "low_risk"],
            help="Clinical risk associated with the disease"
        )
        sample_size = st.number_input("Clinical Sample Size", min_value=10, value=200, 
                                    help="Number of patients in validation study")
    
    if st.button("Generate EU Compliance Report"):
        with st.spinner("Analyzing regulatory requirements..."):
            # Simulate clinical data for demonstration
            np.random.seed(42)
            clinical_data = pd.DataFrame({
                'ground_truth': np.random.choice([0, 1], sample_size, p=[0.7, 0.3]),
                'prediction': np.random.choice([0, 1], sample_size, p=[0.6, 0.4])
            })
            
            report = validator.generate_eu_compliance_report(
                biomarker_name, intended_use, disease_risk, clinical_data
            )
        
        # Display results in expandable sections
        st.subheader("📋 Regulatory Classification")
        classification = report['regulatory_classification']
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("IVDR Classification", classification['classification'])
        with col2:
            st.metric("Risk Level", classification['risk_level'])
        with col3:
            st.metric("Notified Body", "Required" if classification['classification'] != 'A' else "Not Required")
        
        st.write("**Key Requirements:**")
        for req in classification['requirements']:
            st.write(f"- {req}")
        
        # Clinical Performance
        with st.expander("🔬 Clinical Performance Assessment", expanded=True):
            clinical_perf = report['clinical_performance']
            st.write("**Performance Metrics:**")
            metrics = clinical_perf['performance_metrics']
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Sensitivity", f"{metrics['sensitivity']:.3f}")
                st.metric("Specificity", f"{metrics['specificity']:.3f}")
                st.metric("AUC-ROC", f"{metrics.get('auc_roc', 0):.3f}" if metrics.get('auc_roc') else "N/A")
            
            with col2:
                st.metric("PPV", f"{metrics['ppv']:.3f}")
                st.metric("NPV", f"{metrics['npv']:.3f}")
                st.metric("Odds Ratio", f"{metrics['odds_ratio']:.2f}")
            
            st.write(f"**Compliance Assessment:** {clinical_perf['compliance_assessment']}")
            st.write(f"**Evidence Level:** {clinical_perf['clinical_evidence_level']}")
        
        # Technical Documentation
        with st.expander("📚 Technical Documentation Requirements"):
            tech_docs = report['technical_documentation_requirements']
            st.write(f"**Device Class:** {tech_docs['device_class']}")
            st.write("**Required Documentation:**")
            for i, item in enumerate(tech_docs['checklist'], 1):
                st.write(f"{i}. {item}")
        
        # Compliance Timeline
        with st.expander("📅 Compliance Timeline"):
            timeline = report['compliance_timeline']
            st.write("**Key Deadlines:**")
            for device_class, deadline in timeline['regulatory_timeline']['Key Deadlines'].items():
                st.write(f"- {device_class}: {deadline}")
            
            st.write(f"**Estimated Project Duration:** {timeline['estimated_total_duration']}")
        
        # Overall Assessment
        st.subheader("🎯 Overall Compliance Status")
        status = report['overall_compliance_status']
        
        if "HIGH" in status:
            st.error(f"**{status}**")
        elif "MODERATE" in status:
            st.warning(f"**{status}**")
        else:
            st.success(f"**{status}**")
        
        # Next Steps
        st.subheader("🚀 Recommended Next Steps")
        for i, step in enumerate(report['recommended_next_steps'], 1):
            st.write(f"{i}. {step}")
        
        # Export capability
        st.download_button(
            label="📥 Download Compliance Report",
            data=str(report),
            file_name=f"eu_ivdr_compliance_report_{biomarker_name.replace(' ', '_')}.txt",
            mime="text/plain"
        )

def show_roadmap():
    st.header("🔄 Learning Roadmap")
    
    roadmap = [
        {"phase": "1", "weeks": "1-2", "topic": "HCC Data Foundations", "skills": "Clinical features, liver function tests, basic visualization", "status": "✅ Complete"},
        {"phase": "2", "weeks": "3-4", "topic": "Real Data Analysis", "skills": "Data validation, quality control, comprehensive analytics", "status": "✅ Complete"},
        {"phase": "3", "weeks": "5-6", "topic": "Survival Analysis", "skills": "Kaplan-Meier, Cox regression, hazard ratios", "status": "✅ Complete"},
        {"phase": "4", "weeks": "7-8", "topic": "Machine Learning", "skills": "Feature selection, predictive models, validation", "status": "✅ Complete"},
        {"phase": "5", "weeks": "9-10", "topic": "Regulatory Compliance", "skills": "EU IVDR/MDR requirements, clinical evidence", "status": "✅ Complete"},
        {"phase": "6", "weeks": "11-12", "topic": "Clinical Integration", "skills": "Decision support, treatment recommendations, HTA", "status": "🔄 In Progress"},
        {"phase": "7", "weeks": "13-14", "topic": "Multi-omics Integration", "skills": "Genomic, transcriptomic, proteomic data fusion", "status": "⏳ Planned"},
        {"phase": "8", "weeks": "15-16", "topic": "Production Deployment", "skills": "Docker, cloud deployment, API development", "status": "⏳ Planned"}
    ]
    
    for step in roadmap:
        with st.expander(f"Phase {step['phase']} (Weeks {step['weeks']}): {step['topic']} - {step['status']}"):
            st.write(f"**Skills:** {step['skills']}")
            # Simple progress visualization
            if "Complete" in step['status']:
                st.progress(100)
            elif "Progress" in step['status']:
                st.progress(65)
            else:
                st.progress(25)

def show_get_started():
    st.header("🚀 Start Your Local Development")
    
    st.code("""
# 1. Navigate to your project
cd biomarker-discovery-hcc

# 2. Activate virtual environment
# Mac/Linux:
source venv/bin/activate
# Windows:
venv\\Scripts\\activate

# 3. Install requirements (make sure requirements.txt is updated)
pip install -r requirements.txt

# 4. Run the app
streamlit run app.py
    """, language="bash")
    
    st.success("🎉 Your app will open at http://localhost:8501")
    
    st.info("💡 **Next Steps:** Explore all the tabs to understand HCC biology, analyze your data, and build predictive models!")
    
    st.subheader("Required Files Structure:")
    st.code("""
biomarker-discovery-hcc/
├── app.py
├── requirements.txt
├── README.md
└── modules/
    ├── data_loader.py
    ├── learning_biology.py
    ├── real_data_analyzer.py
    ├── survival_analyzer.py
    ├── ml_predictor.py
    └── clinical_validator.py
    """)
    
    st.subheader("Updated requirements.txt:")
    st.code("""
streamlit
pandas
numpy
plotly
scikit-learn
lifelines
matplotlib
scipy
joblib
statsmodels
    """)
    
    # Troubleshooting section
    with st.expander("🛠️ Troubleshooting Common Issues"):
        st.write("""
        **ModuleNotFound errors:**
        - Ensure all module files are in the `modules/` folder
        - Check that virtual environment is activated
        - Run `pip install -r requirements.txt` to install all dependencies
        
        **Data upload issues:**
        - Ensure CSV files are properly formatted
        - Check for consistent data types in columns
        - Remove special characters from column names
        
        **Performance issues:**
        - For large datasets, consider sampling or chunking
        - Ensure adequate system memory
        - Close other resource-intensive applications
        """)

if __name__ == "__main__":
    main()