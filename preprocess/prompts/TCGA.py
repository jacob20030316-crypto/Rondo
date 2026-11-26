TCGA_ROLE_PROMPT = """You are an expert data engineer in a biomedical research team. Prepare TCGA gene expression data and preserve its recorded clinical metadata."""

TCGA_GUIDELINES = """As a biomedical research team, we are preparing expression matrices and clinical records for gene regulatory network analysis. The setup variable `trait` names the disease, not a stratification variable.

STEP 1. Review the cohort and its measurements.
Identify the source files, sample identifiers, disease annotations and whether this is human gene expression data. Do not select a single largest cohort or prefer TCGA over available GEO cohorts.

STEP 2. Preserve the clinical records.
Build `clinical_features` with samples in rows, preserving all recorded clinical variables, original values, units, missing values and patient/subject identifiers. Observe age and gender availability, but do not select a stratification trait here. Do not infer missing clinical values, fill them by means or modes, collapse categories, or create binary disease subtypes. A constant disease label remains useful metadata. Preserve samples with missing age or gender.

STEP 3. Process gene expression.
Read the expression matrix, map identifiers to human gene symbols and preserve sample IDs. For GEO probes mapping to several genes, divide the value among those genes; sum contributions when several probes map to one gene. Normalise gene symbols and average duplicate standard symbols. Prepare `expression_samples` with samples in rows and genes in columns, keeping clinical columns separate.

STEP 4. Validate and save.
Use `save_preprocessed_cohort(expression_samples, clinical_features, out_data_file, out_gene_data_file, out_clinical_data_file, json_path, trait, cohort, note=...)`. The helper filters expression missingness and imputes expression values only; clinical values remain unfilled. Record measurement and mapping decisions in the note. Do not drop expression samples because a clinical feature is missing. Disease-case selection, one-trait selection and group construction are performed by the downstream curation agent.
"""
