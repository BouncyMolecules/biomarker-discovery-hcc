class BiologyLessons:
    def hcc_introduction(self):
        return {
            'title': 'Liver Cancer (HCC) - Hepatocellular Carcinoma',
            'epidemiology': [
                '3rd leading cause of cancer deaths worldwide',
                'Most common in Asia and Africa due to high hepatitis prevalence',
                'Increasing incidence in Western countries due to NAFLD/NASH'
            ],
            'risk_factors': [
                'Chronic Hepatitis B or C infection',
                'Cirrhosis from any cause',
                'Alcohol-related liver disease',
                'Non-alcoholic fatty liver disease (NAFLD)',
                'Aflatoxin exposure (dietary)',
                'Metabolic syndrome and diabetes'
            ],
            'clinical_staging': [
                'Early: Single tumor <5cm or up to 3 tumors <3cm',
                'Intermediate: Multinodular, preserved liver function',
                'Advanced: Vascular invasion or extrahepatic spread',
                'End-stage: Severe liver dysfunction'
            ]
        }
    
    def hcc_biomarkers(self):
        return {
            'title': 'HCC Biomarkers - Current and Emerging',
            'established_biomarkers': [
                'AFP (Alpha-fetoprotein): Most widely used, but limited sensitivity',
                'AFP-L3: Lens culinaris-agglutinin-reactive AFP fraction',
                'DCP (PIVKA-II): Vitamin K absence antagonist II',
                'Imaging: Ultrasound, CT, MRI (LI-RADS criteria)'
            ],
            'emerging_biomarkers': [
                'Liquid biopsy: ctDNA for TERT, CTNNB1 mutations',
                'MicroRNAs: miR-122, miR-21, miR-221',
                'Protein panels: GALAD score, ASAP score',
                'Metabolomics: Altered bile acid profiles'
            ],
            'genomic_landscape': [
                'TERT promoter: Most common mutation (~60%)',
                'CTNNB1: Wnt pathway activation (~30%)',
                'TP53: Late event, associated with poor prognosis',
                'Chromatin remodeling: ARID1A, ARID2 mutations'
            ]
        }
    
    def multi_omics_intro(self):
        return {
            'title': 'Multi-omics in Liver Cancer',
            'concepts': [
                'Genomics: TERT promoter mutations, CTNNB1, TP53',
                'Transcriptomics: Gene expression subtypes',
                'Proteomics: AFP variants, signaling pathway activation',
                'Metabolomics: Altered glucose and lipid metabolism'
            ],
            'datasets': [
                'TCGA-LIHC: Liver hepatocellular carcinoma',
                'ICGC: International Cancer Genome Consortium',
                'HCCDB: Hepatocellular carcinoma database',
                'LiverOmics: Multi-omics liver cancer database'
            ]
        }