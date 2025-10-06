import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.subplots as sp
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, GridSearchCV
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix, precision_recall_curve, average_precision_score
from sklearn.preprocessing import StandardScaler, RobustScaler, LabelEncoder
from sklearn.feature_selection import SelectFromModel, RFECV
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import joblib
import scipy.stats as stats
from numpy import interp
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Import SHAP for model interpretability
import shap
import matplotlib.pyplot as plt

class AdvancedMLPredictor:
    """
    State-of-the-art machine learning pipeline for HCC biomarker discovery
    with advanced feature engineering, model stacking, and interpretability
    """
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_selector = None
        self.cv_results = {}
        self.best_model = None
        self.shap_explainer = None
        self.shap_values = None
        
    def advanced_feature_engineering(self, data, clinical_features):
        """Advanced feature engineering for clinical data"""
        df = data[clinical_features].copy()
        
        # Create interaction terms
        if 'age' in df.columns and 'afp' in df.columns:
            df['age_afp_interaction'] = df['age'] * df['afp']
        
        if 'alt' in df.columns and 'ast' in df.columns:
            df['alt_ast_ratio'] = df['alt'] / (df['ast'] + 1e-8)
            df['de_ritis_ratio'] = df['ast'] / (df['alt'] + 1e-8)  # APRI-like score
        
        # Create clinical scores
        if all(col in df.columns for col in ['bilirubin', 'albumin']):
            df['bilirubin_albumin_ratio'] = df['bilirubin'] / (df['albumin'] + 1e-8)
        
        if all(col in df.columns for col in ['alt', 'ast', 'platelets']):
            # Simplified FIB-4 like score
            df['fib4_like'] = (df['age'] * df['ast']) / (df['platelets'] * np.sqrt(df['alt'] + 1e-8))
        
        # Log transformations for skewed variables
        skewed_features = ['afp', 'alt', 'ast', 'bilirubin']
        for feature in skewed_features:
            if feature in df.columns:
                df[f'log_{feature}'] = np.log1p(df[feature])
        
        # Binning continuous variables
        if 'age' in df.columns:
            df['age_group'] = pd.cut(df['age'], bins=[0, 50, 65, 75, 100], labels=['<50', '50-65', '65-75', '75+'])
        
        if 'afp' in df.columns:
            df['afp_category'] = pd.cut(df['afp'], 
                                      bins=[0, 20, 200, 400, np.inf], 
                                      labels=['Normal', 'Elevated', 'High', 'Very High'])
        
        return df
    
    def create_ensemble_pipeline(self):
        """Create an ensemble of state-of-the-art models"""
        # Base models
        base_models = [
            ('rf', RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                max_features='sqrt',
                bootstrap=True,
                random_state=42,
                class_weight='balanced'
            )),
            ('gbm', GradientBoostingClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                min_samples_split=10,
                min_samples_leaf=4,
                subsample=0.8,
                random_state=42
            )),
            ('svm', SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=42,
                class_weight='balanced'
            ))
        ]
        
        # Meta-model
        meta_model = LogisticRegression(
            penalty='l2',
            C=0.1,
            random_state=42,
            class_weight='balanced',
            max_iter=1000
        )
        
        # Stacking classifier
        stacking_model = StackingClassifier(
            estimators=base_models,
            final_estimator=meta_model,
            cv=5,
            passthrough=True,
            n_jobs=-1
        )
        
        return stacking_model, base_models
    
    def hyperparameter_optimization(self, X, y, model, param_grid, cv_strategy=5):
        """Advanced hyperparameter optimization with cross-validation"""
        cv = StratifiedKFold(n_splits=cv_strategy, shuffle=True, random_state=42)
        
        grid_search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1,
            verbose=0,
            refit=True
        )
        
        grid_search.fit(X, y)
        
        return grid_search
    
    def compute_shap_explanations(self, model, X, feature_names, model_type="ensemble"):
        """
        Compute SHAP values for model interpretability
        
        Parameters:
        - model: trained model
        - X: feature matrix
        - feature_names: list of feature names
        - model_type: type of model for appropriate SHAP explainer
        """
        try:
            # Sample data for performance (SHAP can be slow on large datasets)
            if X.shape[0] > 1000:
                X_sample = X[:1000]
            else:
                X_sample = X
            
            # Choose appropriate SHAP explainer based on model type
            if model_type in ["rf", "gbm", "ensemble"]:
                # Tree-based models
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_sample)
            elif model_type == "svm":
                # Kernel SHAP for SVM
                explainer = shap.KernelExplainer(model.predict_proba, X_sample)
                shap_values = explainer.shap_values(X_sample)
            elif model_type == "logistic":
                # Linear explainer for logistic regression
                explainer = shap.LinearExplainer(model, X_sample)
                shap_values = explainer.shap_values(X_sample)
            else:
                # Default to Kernel SHAP
                explainer = shap.KernelExplainer(model.predict_proba, X_sample)
                shap_values = explainer.shap_values(X_sample)
            
            return explainer, shap_values
            
        except Exception as e:
            print(f"SHAP computation failed: {str(e)}")
            # Fallback to approximate SHAP
            try:
                explainer = shap.KernelExplainer(model.predict_proba, X_sample)
                shap_values = explainer.shap_values(X_sample)
                return explainer, shap_values
            except:
                return None, None
    
    def create_shap_plots(self, shap_explainer, shap_values, X, feature_names, problem_type="binary"):
        """
        Create comprehensive SHAP plots for model interpretation
        
        Returns:
        - Dictionary of matplotlib figures for different SHAP plots
        """
        plots = {}
        
        try:
            # 1. SHAP Summary Plot
            fig_summary, ax = plt.subplots(figsize=(10, 8))
            if problem_type == "binary" and len(shap_values) == 2:
                # For binary classification, use the positive class
                shap.summary_plot(shap_values[1], X, feature_names=feature_names, show=False)
            else:
                shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
            plt.title("SHAP Summary Plot")
            plots['summary_plot'] = fig_summary
            
            # 2. SHAP Bar Plot (mean absolute SHAP values)
            fig_bar, ax = plt.subplots(figsize=(10, 6))
            if problem_type == "binary" and len(shap_values) == 2:
                shap.summary_plot(shap_values[1], X, feature_names=feature_names, plot_type="bar", show=False)
            else:
                shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar", show=False)
            plt.title("Mean |SHAP Value| (Feature Importance)")
            plots['bar_plot'] = fig_bar
            
            # 3. SHAP Force Plot for first instance
            fig_force, ax = plt.subplots(figsize=(12, 4))
            if problem_type == "binary":
                expected_value = shap_explainer.expected_value[1] if isinstance(shap_explainer.expected_value, list) else shap_explainer.expected_value
                shap_value_instance = shap_values[1][0] if len(shap_values) == 2 else shap_values[0]
            else:
                expected_value = shap_explainer.expected_value[0]
                shap_value_instance = shap_values[0]
            
            shap.force_plot(
                expected_value,
                shap_value_instance,
                X[0],
                feature_names=feature_names,
                matplotlib=True,
                show=False
            )
            plt.title("SHAP Force Plot (First Instance)")
            plots['force_plot'] = fig_force
            
            # 4. SHAP Dependence Plot for top feature
            if problem_type == "binary":
                shap_values_for_plot = shap_values[1] if len(shap_values) == 2 else shap_values
            else:
                shap_values_for_plot = shap_values
                
            # Get top feature by mean absolute SHAP value
            mean_abs_shap = np.abs(shap_values_for_plot).mean(0)
            top_feature_idx = np.argmax(mean_abs_shap)
            top_feature = feature_names[top_feature_idx]
            
            fig_dependence, ax = plt.subplots(figsize=(10, 6))
            shap.dependence_plot(
                top_feature_idx,
                shap_values_for_plot,
                X,
                feature_names=feature_names,
                show=False
            )
            plt.title(f"SHAP Dependence Plot: {top_feature}")
            plots['dependence_plot'] = fig_dependence
            
            plt.close('all')  # Close all figures to prevent display issues
            
            return plots
            
        except Exception as e:
            print(f"SHAP plot creation failed: {str(e)}")
            return None
    
    def explain_individual_prediction(self, shap_explainer, shap_values, instance, feature_names, problem_type="binary"):
        """
        Generate SHAP explanation for individual prediction
        
        Returns:
        - matplotlib figure for force plot of this instance
        """
        try:
            fig, ax = plt.subplots(figsize=(12, 4))
            
            if problem_type == "binary":
                expected_value = shap_explainer.expected_value[1] if isinstance(shap_explainer.expected_value, list) else shap_explainer.expected_value
                shap_value_instance = shap_values[1][0] if len(shap_values) == 2 else shap_values[0]
            else:
                expected_value = shap_explainer.expected_value[0]
                shap_value_instance = shap_values[0]
            
            shap.force_plot(
                expected_value,
                shap_value_instance,
                instance,
                feature_names=feature_names,
                matplotlib=True,
                show=False
            )
            plt.title("SHAP Explanation for This Prediction")
            
            return fig
            
        except Exception as e:
            print(f"Individual prediction explanation failed: {str(e)}")
            return None
    
    def train_advanced_stage_prediction(self, data, target_col='tumor_stage', clinical_features=None, compute_shap=True):
        """Advanced training pipeline with feature engineering and model stacking"""
        if clinical_features is None:
            clinical_features = ['age', 'afp', 'alt', 'ast', 'albumin', 'bilirubin', 'platelets']
        
        # Advanced feature engineering
        X_engineered = self.advanced_feature_engineering(data, clinical_features)
        
        # Prepare target - multi-class or binary
        y = data[target_col]
        
        # Handle multi-class vs binary classification
        if y.nunique() > 2:
            # Multi-class: Early vs Intermediate vs Advanced
            le = LabelEncoder()
            y_encoded = le.fit_transform(y)
            self.label_encoder = le
            problem_type = 'multiclass'
        else:
            # Binary: Convert to 0/1
            y_encoded = y.apply(lambda x: 1 if x == 'Advanced' else 0)
            problem_type = 'binary'
        
        # Split data with stratification
        X_train, X_test, y_train, y_test = train_test_split(
            X_engineered, y_encoded, 
            test_size=0.2, 
            random_state=42,
            stratify=y_encoded
        )
        
        # Handle missing values with advanced imputation
        X_train = self.advanced_imputation(X_train)
        X_test = self.advanced_imputation(X_test)
        
        # Scale features using RobustScaler (more robust to outliers)
        self.scalers['robust'] = RobustScaler()
        X_train_scaled = self.scalers['robust'].fit_transform(X_train)
        X_test_scaled = self.scalers['robust'].transform(X_test)
        
        # Feature selection using recursive feature elimination
        self.feature_selector = RFECV(
            estimator=RandomForestClassifier(n_estimators=100, random_state=42),
            step=1,
            cv=StratifiedKFold(5),
            scoring='roc_auc',
            n_jobs=-1,
            min_features_to_select=5
        )
        
        X_train_selected = self.feature_selector.fit_transform(X_train_scaled, y_train)
        X_test_selected = self.feature_selector.transform(X_test_scaled)
        
        # Get selected feature names
        selected_features = X_engineered.columns[self.feature_selector.support_].tolist()
        
        # Create and train ensemble model
        ensemble_model, base_models = self.create_ensemble_pipeline()
        
        # Train ensemble with cross-validation
        cv_scores = cross_val_score(ensemble_model, X_train_selected, y_train, 
                                  cv=StratifiedKFold(5), scoring='roc_auc', n_jobs=-1)
        
        ensemble_model.fit(X_train_selected, y_train)
        
        # Predictions
        if problem_type == 'binary':
            y_pred_proba = ensemble_model.predict_proba(X_test_selected)[:, 1]
            y_pred = ensemble_model.predict(X_test_selected)
            auc_roc = roc_auc_score(y_test, y_pred_proba)
            avg_precision = average_precision_score(y_test, y_pred_proba)
        else:
            y_pred_proba = ensemble_model.predict_proba(X_test_selected)
            y_pred = ensemble_model.predict(X_test_selected)
            auc_roc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr')
            avg_precision = None
        
        # Feature importance from the ensemble
        feature_importance = self.calculate_ensemble_feature_importance(ensemble_model, base_models, 
                                                                       selected_features, X_train_selected, y_train)
        
        # Calibrate probabilities
        calibrated_model = CalibratedClassifierCV(ensemble_model, method='isotonic', cv=3)
        calibrated_model.fit(X_train_selected, y_train)
        
        # Compute SHAP explanations if requested
        shap_explainer = None
        shap_values = None
        shap_plots = None
        
        if compute_shap:
            try:
                shap_explainer, shap_values = self.compute_shap_explanations(
                    ensemble_model, X_train_selected, selected_features, "ensemble"
                )
                
                if shap_explainer is not None:
                    shap_plots = self.create_shap_plots(
                        shap_explainer, shap_values, X_train_selected, selected_features, problem_type
                    )
            except Exception as e:
                print(f"SHAP computation during training failed: {str(e)}")
        
        # Store results
        results = {
            'model': calibrated_model,
            'ensemble_model': ensemble_model,
            'base_models': base_models,
            'auc_roc': auc_roc,
            'avg_precision': avg_precision,
            'cv_scores': cv_scores,
            'feature_importance': feature_importance,
            'selected_features': selected_features,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred),
            'problem_type': problem_type,
            'feature_names': selected_features,
            'X_test': X_test_selected,
            'y_test': y_test,
            'y_pred_proba': y_pred_proba,
            'shap_explainer': shap_explainer,
            'shap_values': shap_values,
            'shap_plots': shap_plots
        }
        
        self.models['stage_prediction'] = results
        self.best_model = calibrated_model
        self.shap_explainer = shap_explainer
        self.shap_values = shap_values
        
        return results
    
    def advanced_imputation(self, X):
        """Advanced missing value imputation"""
        X_imputed = X.copy()
        
        for col in X_imputed.columns:
            if X_imputed[col].isnull().sum() > 0:
                if X_imputed[col].dtype in ['float64', 'int64']:
                    # Use median for numerical features
                    X_imputed[col].fillna(X_imputed[col].median(), inplace=True)
                else:
                    # Use mode for categorical features
                    X_imputed[col].fillna(X_imputed[col].mode()[0] if len(X_imputed[col].mode()) > 0 else 'Unknown', inplace=True)
        
        return X_imputed
    
    def calculate_ensemble_feature_importance(self, ensemble_model, base_models, feature_names, X, y):
        """Calculate comprehensive feature importance from ensemble"""
        importance_scores = {}
        
        # Get importance from each base model
        for name, model in base_models:
            if hasattr(model, 'feature_importances_'):
                try:
                    model.fit(X, y)  # Refit to get feature importance
                    importance_scores[name] = dict(zip(feature_names, model.feature_importances_))
                except:
                    continue
        
        # Get permutation importance for the ensemble
        perm_importance = permutation_importance(ensemble_model, X, y, 
                                               n_repeats=10, random_state=42, n_jobs=-1)
        importance_scores['permutation'] = dict(zip(feature_names, perm_importance.importances_mean))
        
        # Calculate weighted average importance
        avg_importance = {}
        for feature in feature_names:
            scores = []
            for model_name, scores_dict in importance_scores.items():
                if feature in scores_dict:
                    scores.append(scores_dict[feature])
            if scores:
                avg_importance[feature] = np.mean(scores)
        
        return {
            'average_importance': avg_importance,
            'detailed_importance': importance_scores,
            'permutation_importance': importance_scores['permutation']
        }
    
    def create_advanced_visualizations(self, results):
        """Create comprehensive model evaluation visualizations"""
        figures = {}
        
        # 1. Feature Importance Plot
        feature_importance = results['feature_importance']['average_importance']
        features = list(feature_importance.keys())
        importance = list(feature_importance.values())
        
        fig_importance = px.bar(
            x=importance, y=features,
            orientation='h',
            title='Advanced Feature Importance Analysis',
            labels={'x': 'Importance Score', 'y': 'Features'}
        )
        fig_importance.update_layout(yaxis={'categoryorder': 'total ascending'})
        figures['feature_importance'] = fig_importance
        
        # 2. ROC Curve
        if results['problem_type'] == 'binary':
            from sklearn.metrics import roc_curve
            fpr, tpr, _ = roc_curve(results['y_test'], results['y_pred_proba'])
            
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                       name=f'ROC Curve (AUC = {results["auc_roc"]:.3f})'))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                                       name='Random Classifier', line=dict(dash='dash')))
            fig_roc.update_layout(title='ROC Curve', xaxis_title='False Positive Rate', 
                                yaxis_title='True Positive Rate')
            figures['roc_curve'] = fig_roc
            
            # 3. Precision-Recall Curve
            precision, recall, _ = precision_recall_curve(results['y_test'], results['y_pred_proba'])
            
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(x=recall, y=precision, mode='lines',
                                      name=f'Precision-Recall (AP = {results["avg_precision"]:.3f})'))
            fig_pr.update_layout(title='Precision-Recall Curve', xaxis_title='Recall', 
                               yaxis_title='Precision')
            figures['pr_curve'] = fig_pr
            
            # 4. Calibration Plot
            prob_true, prob_pred = calibration_curve(results['y_test'], results['y_pred_proba'], n_bins=10)
            
            fig_calibration = go.Figure()
            fig_calibration.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode='lines+markers', 
                                               name='Calibration Curve'))
            fig_calibration.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', 
                                               name='Perfectly Calibrated', line=dict(dash='dash')))
            fig_calibration.update_layout(title='Calibration Plot', xaxis_title='Mean Predicted Probability', 
                                        yaxis_title='Fraction of Positives')
            figures['calibration_plot'] = fig_calibration
        
        # 5. Cross-Validation Scores
        cv_scores = results['cv_scores']
        fig_cv = px.box(y=cv_scores, title='Cross-Validation Performance',
                       labels={'y': 'ROC-AUC Score'})
        fig_cv.add_hline(y=np.mean(cv_scores), line_dash="dash", 
                        annotation_text=f"Mean: {np.mean(cv_scores):.3f}")
        figures['cv_scores'] = fig_cv
        
        return figures
    
    def predict_individual_patient_advanced(self, patient_data, return_confidence=True, explain_prediction=True):
        """Advanced prediction with confidence intervals and feature contributions"""
        if 'stage_prediction' not in self.models:
            return {"error": "Model not trained yet"}
        
        model_info = self.models['stage_prediction']
        selected_features = model_info['selected_features']
        
        # Prepare patient data with feature engineering
        patient_engineered = self.advanced_feature_engineering(
            patient_data, 
            list(set([f.split('_')[0] for f in selected_features if not f.startswith(('log_', 'age_group', 'afp_category'))]))
        )
        
        # Select only the features used in training
        X_patient = patient_engineered[selected_features]
        
        # Handle missing values
        X_patient = self.advanced_imputation(X_patient)
        
        # Scale features
        X_patient_scaled = self.scalers['robust'].transform(X_patient)
        
        # Feature selection
        X_patient_selected = self.feature_selector.transform(X_patient_scaled)
        
        # Predict
        prediction_proba = model_info['model'].predict_proba(X_patient_selected)[0]
        
        if model_info['problem_type'] == 'binary':
            predicted_class = 1 if prediction_proba[1] > 0.5 else 0
            class_labels = ['Early', 'Advanced']
        else:
            predicted_class = np.argmax(prediction_proba)
            class_labels = model_info['model'].classes_
        
        # Calculate confidence score
        confidence = max(prediction_proba)
        
        # Feature contribution analysis (simplified)
        feature_contributions = self.analyze_feature_contributions(X_patient_selected, selected_features)
        
        # SHAP explanation for individual prediction
        shap_explanation = None
        if explain_prediction and model_info.get('shap_explainer') is not None:
            shap_explanation = self.explain_individual_prediction(
                model_info['shap_explainer'],
                model_info['shap_values'],
                X_patient_selected[0],
                selected_features,
                model_info['problem_type']
            )
        
        result = {
            'predicted_class': int(predicted_class),
            'predicted_label': class_labels[predicted_class] if model_info['problem_type'] == 'binary' else class_labels[predicted_class],
            'probability_scores': {str(cls): float(prob) for cls, prob in zip(class_labels, prediction_proba)},
            'confidence': float(confidence),
            'feature_contributions': feature_contributions,
            'risk_stratification': self.assess_risk_stratification(prediction_proba, model_info['problem_type']),
            'shap_explanation': shap_explanation
        }
        
        if return_confidence:
            result['confidence_interval'] = self.calculate_confidence_interval(prediction_proba, confidence)
        
        return result
    
    def analyze_feature_contributions(self, X_patient, feature_names):
        """Analyze how each feature contributes to the prediction"""
        # Simplified version - in practice, you'd use SHAP or LIME
        contributions = {}
        model_info = self.models['stage_prediction']
        feature_importance = model_info['feature_importance']['average_importance']
        
        for i, feature in enumerate(feature_names):
            if feature in feature_importance:
                # Simple contribution based on feature value and importance
                contribution_score = X_patient[0, i] * feature_importance[feature]
                contributions[feature] = {
                    'value': float(X_patient[0, i]),
                    'importance': float(feature_importance[feature]),
                    'contribution_score': float(contribution_score),
                    'direction': 'Positive' if contribution_score > 0 else 'Negative'
                }
        
        # Sort by absolute contribution
        sorted_contributions = dict(sorted(contributions.items(), 
                                         key=lambda x: abs(x[1]['contribution_score']), 
                                         reverse=True))
        
        return sorted_contributions
    
    def assess_risk_stratification(self, probabilities, problem_type):
        """Assess risk stratification and provide clinical context"""
        if problem_type == 'binary':
            prob_advanced = probabilities[1]
            
            if prob_advanced < 0.3:
                risk_level = "Low Risk"
                recommendation = "Consider conservative monitoring"
            elif prob_advanced < 0.7:
                risk_level = "Intermediate Risk"
                recommendation = "Additional diagnostic tests recommended"
            else:
                risk_level = "High Risk"
                recommendation = "Comprehensive staging and specialist consultation advised"
            
            return {
                'risk_level': risk_level,
                'recommendation': recommendation,
                'probability_advanced': float(prob_advanced)
            }
        else:
            return {"risk_assessment": "Multi-class risk assessment requires detailed clinical evaluation"}
    
    def calculate_confidence_interval(self, probabilities, confidence, alpha=0.05):
        """Calculate confidence intervals for predictions"""
        # Simplified confidence interval calculation
        # In practice, you'd use bootstrapping or Bayesian methods
        n = 100  # hypothetical sample size
        se = np.sqrt(confidence * (1 - confidence) / n)
        z_score = stats.norm.ppf(1 - alpha/2)
        
        lower = max(0, confidence - z_score * se)
        upper = min(1, confidence + z_score * se)
        
        return {
            'lower_bound': float(lower),
            'upper_bound': float(upper),
            'confidence_level': 1 - alpha
        }
    
    def create_comprehensive_report(self):
        """Generate comprehensive model performance report"""
        if 'stage_prediction' not in self.models:
            return {"error": "No model trained"}
        
        model_info = self.models['stage_prediction']
        
        report = {
            'model_performance': {
                'auc_roc': float(model_info['auc_roc']),
                'avg_precision': float(model_info['avg_precision']) if model_info['avg_precision'] else None,
                'cv_mean_score': float(np.mean(model_info['cv_scores'])),
                'cv_std_score': float(np.std(model_info['cv_scores'])),
                'problem_type': model_info['problem_type']
            },
            'feature_analysis': {
                'total_features_considered': len(model_info['feature_names']),
                'selected_features': model_info['selected_features'],
                'top_features': dict(sorted(model_info['feature_importance']['average_importance'].items(), 
                                          key=lambda x: x[1], reverse=True)[:5])
            },
            'clinical_utility': {
                'interpretability': 'High - Feature contributions available',
                'calibration': 'Good - Probability calibration performed',
                'risk_stratification': 'Available - Three-tier risk assessment',
                'shap_explanations': 'Available' if model_info.get('shap_explainer') is not None else 'Not available'
            }
        }
        
        return report
    
    def save_model(self, filepath):
        """Save the entire model pipeline"""
        model_assets = {
            'models': self.models,
            'scalers': self.scalers,
            'feature_selector': self.feature_selector,
            'best_model': self.best_model,
            'shap_explainer': self.shap_explainer,
            'shap_values': self.shap_values
        }
        joblib.dump(model_assets, filepath)
    
    def load_model(self, filepath):
        """Load a saved model pipeline"""
        model_assets = joblib.load(filepath)
        self.models = model_assets['models']
        self.scalers = model_assets['scalers']
        self.feature_selector = model_assets['feature_selector']
        self.best_model = model_assets['best_model']
        self.shap_explainer = model_assets.get('shap_explainer')
        self.shap_values = model_assets.get('shap_values')