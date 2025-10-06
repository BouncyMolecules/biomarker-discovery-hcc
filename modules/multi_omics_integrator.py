import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import warnings
warnings.filterwarnings('ignore')

class MultiOmicsIntegrator:
    """
    Integrate genomic, transcriptomic, and proteomic data for comprehensive biomarker discovery
    """
    
    def __init__(self):
        self.omics_data = {}
        self.integrated_results = {}
    
    def load_sample_multi_omics_data(self):
        """Create simulated multi-omics HCC data"""
        np.random.seed(42)
        n_patients = 150
        
        # Patient metadata
        clinical_data = {
            'patient_id': [f'HCC-{i:03d}' for i in range(n_patients)],
            'tumor_stage': np.random.choice(['Early', 'Intermediate', 'Advanced'], n_patients, p=[0.3, 0.4, 0.3]),
            'survival_days': np.random.exponential(800, n_patients),
            'event_occurred': np.random.choice([0, 1], n_patients, p=[0.4, 0.6])
        }
        
        # Genomic data (mutations)
        genomic_genes = ['TP53', 'CTNNB1', 'AXIN1', 'ARID1A', 'TERT_promoter', 'CDKN2A']
        genomic_data = {}
        for gene in genomic_genes:
            # Binary mutation status (0=wildtype, 1=mutated)
            if gene == 'TERT_promoter':
                mutation_rate = 0.6  # High in HCC
            elif gene in ['CTNNB1', 'TP53']:
                mutation_rate = 0.3
            else:
                mutation_rate = 0.15
            genomic_data[f'{gene}_mut'] = np.random.binomial(1, mutation_rate, n_patients)
        
        # Transcriptomic data (RNA expression)
        rna_genes = ['GPC3', 'AFP', 'DLK1', 'SALL4', 'EPCAM', 'KRT19', 'CD133', 'CD44']
        transcriptomic_data = {}
        for gene in rna_genes:
            base_expression = np.random.normal(10, 3, n_patients)
            # Stage-specific expression patterns
            if gene in ['GPC3', 'AFP']:
                stage_effect = (clinical_data['tumor_stage'] == 'Advanced') * np.random.normal(3, 1, n_patients)
            elif gene in ['CD133', 'CD44']:  # Stemness markers
                stage_effect = (clinical_data['tumor_stage'] == 'Advanced') * np.random.normal(2, 1, n_patients)
            else:
                stage_effect = 0
            transcriptomic_data[f'{gene}_expr'] = base_expression + stage_effect
        
        # Proteomic data (protein abundance)
        protein_marks = ['AFP_protein', 'GPC3_protein', 'HSP70', 'GS', 'CK19', 'CD34']
        proteomic_data = {}
        for protein in protein_marks:
            base_abundance = np.random.lognormal(2, 0.8, n_patients)
            # Correlate with genomic mutations
            if protein == 'GPC3_protein' and 'CTNNB1_mut' in genomic_data:
                mutation_effect = genomic_data['CTNNB1_mut'] * np.random.normal(1.5, 0.5, n_patients)
            elif protein == 'GS_protein' and 'CTNNB1_mut' in genomic_data:
                mutation_effect = genomic_data['CTNNB1_mut'] * np.random.normal(2, 0.6, n_patients)
            else:
                mutation_effect = 0
            proteomic_data[protein] = base_abundance + mutation_effect
        
        # Combine all data
        self.omics_data = {
            'clinical': pd.DataFrame(clinical_data),
            'genomic': pd.DataFrame(genomic_data),
            'transcriptomic': pd.DataFrame(transcriptomic_data),
            'proteomic': pd.DataFrame(proteomic_data)
        }
        
        return self.omics_data
    
    def integrate_omics_layers(self, method='pca'):
        """Integrate multiple omics layers using dimensionality reduction"""
        # Combine all omics data
        genomic_df = self.omics_data['genomic']
        transcriptomic_df = self.omics_data['transcriptomic']
        proteomic_df = self.omics_data['proteomic']
        
        # Standardize data
        scaler = StandardScaler()
        genomic_std = pd.DataFrame(
            scaler.fit_transform(genomic_df),
            columns=genomic_df.columns,
            index=genomic_df.index
        )
        transcriptomic_std = pd.DataFrame(
            scaler.fit_transform(transcriptomic_df),
            columns=transcriptomic_df.columns,
            index=transcriptomic_df.index
        )
        proteomic_std = pd.DataFrame(
            scaler.fit_transform(proteomic_df),
            columns=proteomic_df.columns,
            index=proteomic_df.index
        )
        
        # Concatenate all omics data
        combined_data = pd.concat([genomic_std, transcriptomic_std, proteomic_std], axis=1)
        
        integration_results = {}
        
        if method == 'pca':
            # Principal Component Analysis
            pca = PCA(n_components=3)
            pca_result = pca.fit_transform(combined_data)
            integration_results['pca'] = {
                'coordinates': pca_result,
                'explained_variance': pca.explained_variance_ratio_,
                'loadings': pd.DataFrame(
                    pca.components_.T,
                    columns=[f'PC{i+1}' for i in range(3)],
                    index=combined_data.columns
                )
            }
        
        elif method == 'umap':
            # UMAP for non-linear dimensionality reduction
            reducer = umap.UMAP(n_components=3, random_state=42)
            umap_result = reducer.fit_transform(combined_data)
            integration_results['umap'] = {
                'coordinates': umap_result,
                'model': reducer
            }
        
        elif method == 'tsne':
            # t-SNE for visualization
            tsne = TSNE(n_components=3, random_state=42, perplexity=30)
            tsne_result = tsne.fit_transform(combined_data)
            integration_results['tsne'] = {
                'coordinates': tsne_result
            }
        
        self.integrated_results[method] = integration_results[method]
        return integration_results[method]
    
    def create_multi_omics_plot(self, integration_result, color_by='tumor_stage', method='pca'):
        """Create 3D plot of integrated multi-omics data"""
        clinical_data = self.omics_data['clinical']
        coordinates = integration_result['coordinates']
        
        # Create plot data
        plot_data = pd.DataFrame({
            'x': coordinates[:, 0],
            'y': coordinates[:, 1],
            'z': coordinates[:, 2] if coordinates.shape[1] > 2 else np.zeros(len(coordinates)),
            'patient_id': clinical_data['patient_id'],
            'color_group': clinical_data[color_by] if color_by in clinical_data.columns else 'All'
        })
        
        if coordinates.shape[1] == 3:
            # 3D plot
            fig = px.scatter_3d(
                plot_data, x='x', y='y', z='z',
                color='color_group',
                hover_data=['patient_id'],
                title=f'Multi-Omics Integration ({method.upper()}) - Colored by {color_by}',
                labels={'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2', 'z': f'{method.upper()} 3'}
            )
        else:
            # 2D plot
            fig = px.scatter(
                plot_data, x='x', y='y',
                color='color_group',
                hover_data=['patient_id'],
                title=f'Multi-Omics Integration ({method.upper()}) - Colored by {color_by}',
                labels={'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2'}
            )
        
        return fig
    
    def find_multi_omics_biomarkers(self, target_variable='tumor_stage'):
        """Find biomarkers that are significant across multiple omics layers"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_selection import SelectKBest, f_classif
        import scipy.stats as stats
        
        clinical_data = self.omics_data['clinical']
        target = clinical_data[target_variable]
        
        # Combine all features
        all_features = pd.concat([
            self.omics_data['genomic'],
            self.omics_data['transcriptomic'], 
            self.omics_data['proteomic']
        ], axis=1)
        
        biomarker_results = {}
        
        # 1. Univariate analysis
        univariate_scores = {}
        for feature in all_features.columns:
            if target_variable == 'tumor_stage':
                # ANOVA for multiple groups
                groups = [all_features[feature][target == stage] for stage in target.unique()]
                f_stat, p_value = stats.f_oneway(*groups)
            else:
                # t-test for binary outcomes
                group1 = all_features[feature][target == target.unique()[0]]
                group2 = all_features[feature][target == target.unique()[1]]
                t_stat, p_value = stats.ttest_ind(group1, group2)
            
            univariate_scores[feature] = {
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        # 2. Random Forest feature importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(all_features, target)
        feature_importance = pd.DataFrame({
            'feature': all_features.columns,
            'importance': rf.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # 3. Multi-omics biomarker scoring
        multi_omics_biomarkers = []
        for feature in all_features.columns:
            omics_type = self._get_omics_type(feature)
            univariate_p = univariate_scores[feature]['p_value']
            rf_importance = feature_importance[feature_importance['feature'] == feature]['importance'].values[0]
            
            # Combined score (lower p-value and higher importance are better)
            combined_score = -np.log10(univariate_p + 1e-10) * rf_importance
            
            multi_omics_biomarkers.append({
                'biomarker': feature,
                'omics_type': omics_type,
                'p_value': univariate_p,
                'rf_importance': rf_importance,
                'combined_score': combined_score,
                'significant': univariate_p < 0.05
            })
        
        biomarker_df = pd.DataFrame(multi_omics_biomarkers).sort_values('combined_score', ascending=False)
        
        return {
            'univariate_analysis': univariate_scores,
            'feature_importance': feature_importance,
            'multi_omics_biomarkers': biomarker_df,
            'top_biomarkers': biomarker_df.head(10)
        }
    
    def _get_omics_type(self, feature_name):
        """Determine omics type from feature name"""
        if '_mut' in feature_name:
            return 'Genomic'
        elif '_expr' in feature_name:
            return 'Transcriptomic'
        elif '_protein' in feature_name or feature_name in ['HSP70', 'GS', 'CK19', 'CD34']:
            return 'Proteomic'
        else:
            return 'Unknown'
    
    def create_biomarker_network(self, top_n=15):
        """Create a network visualization of top multi-omics biomarkers"""
        biomarker_results = self.find_multi_omics_biomarkers()
        top_biomarkers = biomarker_results['top_biomarkers'].head(top_n)
        
        # Create nodes (biomarkers)
        nodes = []
        for _, biomarker in top_biomarkers.iterrows():
            nodes.append({
                'id': biomarker['biomarker'],
                'label': biomarker['biomarker'],
                'group': biomarker['omics_type'],
                'value': biomarker['combined_score'],
                'title': f"{biomarker['omics_type']}<br>p-value: {biomarker['p_value']:.2e}<br>Score: {biomarker['combined_score']:.3f}"
            })
        
        # Create edges based on correlation
        edges = []
        all_features = pd.concat([self.omics_data['genomic'], self.omics_data['transcriptomic'], self.omics_data['proteomic']], axis=1)
        
        for i, row1 in top_biomarkers.iterrows():
            for j, row2 in top_biomarkers.iterrows():
                if i < j:  # Avoid duplicates and self-connections
                    corr = all_features[row1['biomarker']].corr(all_features[row2['biomarker']])
                    if abs(corr) > 0.3:  Only show strong correlations
                        edges.append({
                            'from': row1['biomarker'],
                            'to': row2['biomarker'],
                            'value': abs(corr),
                            'title': f"Correlation: {corr:.3f}",
                            'color': '#ff0000' if corr < 0 else '#0000ff'
                        })
        
        return {
            'nodes': nodes,
            'edges': edges,
            'top_biomarkers': top_biomarkers
        }
    
    def pathway_analysis(self, biomarker_list):
        """Perform pathway enrichment analysis on significant biomarkers"""
        # Mock pathway analysis - in real implementation, connect to g:Profiler or similar
        hcc_pathways = {
            'Wnt/beta-catenin signaling': ['CTNNB1_mut', 'CTNNB1_expr', 'GS_protein', 'AXIN1_mut'],
            'p53 signaling': ['TP53_mut', 'TP53_expr', 'CDKN2A_mut'],
            'Hedgehog signaling': ['GPC3_expr', 'GPC3_protein'],
            'Stemness pathways': ['CD133_expr', 'CD44_expr', 'EPCAM_expr'],
            'Angiogenesis': ['CD34_protein', 'VEGFA_expr'],
            'Cell proliferation': ['SALL4_expr', 'KRT19_expr', 'DLK1_expr']
        }
        
        pathway_results = []
        for pathway, genes in hcc_pathways.items():
            overlapping_genes = set(biomarker_list) & set(genes)
            if overlapping_genes:
                pathway_results.append({
                    'pathway': pathway,
                    'overlapping_genes': list(overlapping_genes),
                    'overlap_count': len(overlapping_genes),
                    'total_genes_in_pathway': len(genes),
                    'enrichment_score': len(overlapping_genes) / len(genes)
                })
        
        return sorted(pathway_results, key=lambda x: x['enrichment_score'], reverse=True)