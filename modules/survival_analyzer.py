import pandas as pd
import numpy as np
import plotly.graph_objects as go
from lifelines import KaplanMeierFitter, CoxPHFitter
import warnings
warnings.filterwarnings('ignore')

class SurvivalAnalyzer:
    def __init__(self):
        self.kmf = KaplanMeierFitter()
    
    def kaplan_meier_analysis(self, data, duration_col, event_col, group_col=None):
        """Perform Kaplan-Meier survival analysis"""
        results = {}
        
        if group_col:
            groups = data[group_col].unique()
            for group in groups:
                group_data = data[data[group_col] == group]
                self.kmf.fit(
                    group_data[duration_col], 
                    group_data[event_col], 
                    label=str(group)
                )
                results[group] = {
                    'survival_function': self.kmf.survival_function_,
                    'median_survival': self.kmf.median_survival_time_,
                    'confidence_interval': self.kmf.confidence_interval_
                }
        else:
            self.kmf.fit(data[duration_col], data[event_col])
            results['overall'] = {
                'survival_function': self.kmf.survival_function_,
                'median_survival': self.kmf.median_survival_time_,
                'confidence_interval': self.kmf.confidence_interval_
            }
        
        return results
    
    def create_survival_plot(self, survival_results, title="Kaplan-Meier Survival Curve"):
        """Create interactive survival plot"""
        fig = go.Figure()
        
        for group, result in survival_results.items():
            sf = result['survival_function']
            ci = result['confidence_interval']
            
            fig.add_trace(go.Scatter(
                x=sf.index,
                y=sf.iloc[:, 0],
                mode='lines',
                name=f'{group} (Median: {result["median_survival"]:.1f} days)',
                line=dict(width=3)
            ))
            
            # Add confidence interval
            fig.add_trace(go.Scatter(
                x=ci.index.tolist() + ci.index.tolist()[::-1],
                y=ci.iloc[:, 0].tolist() + ci.iloc[:, 1].tolist()[::-1],
                fill='toself',
                fillcolor='rgba(0,100,80,0.2)',
                line=dict(color='rgba(255,255,255,0)'),
                showlegend=False,
                name=f'{group} CI'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time (Days)',
            yaxis_title='Survival Probability',
            hovermode='x unified'
        )
        return fig
    
    def cox_regression_analysis(self, data, duration_col, event_col, covariates):
        """Perform Cox proportional hazards regression"""
        cph = CoxPHFitter()
        cph.fit(
            data[[duration_col, event_col] + covariates], 
            duration_col=duration_col, 
            event_col=event_col
        )
        
        return {
            'summary': cph.summary,
            'hazard_ratios': cph.hazard_ratios_,
            'concordance_index': cph.concordance_index_
        }