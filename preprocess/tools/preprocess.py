import gzip
import io
import json
import os
import re
# import fcntl, windows incompatible
from filelock import FileLock # cross-platform file locking library, Windows/Linux/macOS
from typing import Callable, Optional, List, Tuple, Dict, Union, Any

import pandas as pd
import numpy as np

def geo_get_relevant_filepaths(cohort_dir: str) -> Tuple[str, str]:
    """Find the file paths of a SOFT file and a matrix file from the given data directory of a cohort.
    If there are multiple SOFT files or matrix files, simply choose the first one. Used for the GEO dataset.
    """
    files = os.listdir(cohort_dir)
    soft_files = [f for f in files if 'soft' in f.lower()]
    matrix_files = [f for f in files if 'matrix' in f.lower()]
    assert len(soft_files) > 0 and len(matrix_files) > 0
    soft_file_path = os.path.join(cohort_dir, soft_files[0])
    matrix_file_path = os.path.join(cohort_dir, matrix_files[0])

    return soft_file_path, matrix_file_path


def tcga_get_relevant_filepaths(cohort_dir: str) -> Tuple[str, str]:
    """Find the file paths of a clinical file and a genetic file from the given data directory of a cohort.
    If there are multiple clinical or genetic data files, simply choose the first one. Used for the TCGA Xena dataset.
    """
    files = os.listdir(cohort_dir)
    clinical_files = [f for f in files if 'clinicalmatrix' in f.lower()]
    genetic_files = [f for f in files if 'pancan' in f.lower()]
    clinical_file_path = os.path.join(cohort_dir, clinical_files[0])
    genetic_file_path = os.path.join(cohort_dir, genetic_files[0])
    return clinical_file_path, genetic_file_path


def line_generator_utf(source: str, source_type: str) -> str:
    """Generator that yields lines from a file or a string.

    Parameters:
    - source: File path or string content.
    - source_type: 'file' or 'string'.
    """
    if source_type == 'file':
        with gzip.open(source, 'rt', encoding='utf-8') as f:
            for line in f:
                yield line.strip()
    elif source_type == 'string':
        for line in source.split('\n'):
            yield line.strip()
    else:
        raise ValueError("source_type must be 'file' or 'string'")


def filter_content_by_prefix(
        source: str,
        prefixes_a: List[str],
        prefixes_b: Optional[List[str]] = None,
        unselect: bool = False,
        source_type: str = 'file',
        return_df_a: bool = True,
        return_df_b: bool = True
) -> Tuple[Union[str, pd.DataFrame], Optional[Union[str, pd.DataFrame]]]:
    """
    Filters rows from a file or a list of strings based on specified prefixes.

    Parameters:
    - source (str): File path or string content to filter.
    - prefixes_a (List[str]): Primary list of prefixes to filter by.
    - prefixes_b (Optional[List[str]]): Optional secondary list of prefixes to filter by.
    - unselect (bool): If True, selects rows that do not start with the specified prefixes.
    - source_type (str): 'file' if source is a file path, 'string' if source is a string of text.
    - return_df_a (bool): If True, returns filtered content for prefixes_a as a pandas DataFrame.
    - return_df_b (bool): If True, and if prefixes_b is provided, returns filtered content for prefixes_b as a pandas DataFrame.

    Returns:
    - Tuple: A tuple where the first element is the filtered content for prefixes_a, and the second element is the filtered content for prefixes_b.
    """
    filtered_lines_a = []
    filtered_lines_b = []
    prefix_set_a = set(prefixes_a)
    if prefixes_b is not None:
        prefix_set_b = set(prefixes_b)

    # Use generator to get lines
    for line in line_generator_utf(source, source_type):
        matched_a = any(line.startswith(prefix) for prefix in prefix_set_a)
        if matched_a != unselect:
            filtered_lines_a.append(line)
        if prefixes_b is not None:
            matched_b = any(line.startswith(prefix) for prefix in prefix_set_b)
            if matched_b != unselect:
                filtered_lines_b.append(line)

    filtered_content_a = '\n'.join(filtered_lines_a)
    if return_df_a:
        filtered_content_a = pd.read_csv(io.StringIO(filtered_content_a), delimiter='\t', low_memory=False,
                                         on_bad_lines='skip')
    filtered_content_b = None
    if filtered_lines_b:
        filtered_content_b = '\n'.join(filtered_lines_b)
        if return_df_b:
            filtered_content_b = pd.read_csv(io.StringIO(filtered_content_b), delimiter='\t', low_memory=False,
                                             on_bad_lines='skip')

    return filtered_content_a, filtered_content_b


def get_background_and_clinical_data(file_path: str,
                                     prefixes_a: List[str] = ['!Series_title', '!Series_summary',
                                                              '!Series_overall_design'],
                                     prefixes_b: List[str] = ['!Sample_geo_accession', '!Sample_characteristics_ch1']
                                     ) -> Tuple[str, pd.DataFrame]:
    """Extract background information and clinical data from a matrix file."""
    background_info, clinical_data = filter_content_by_prefix(file_path, prefixes_a, prefixes_b, unselect=False,
                                                              source_type='file',
                                                              return_df_a=False, return_df_b=True)
    return background_info, clinical_data


def get_gene_annotation(file_path: str, prefixes: List[str] = ['^', '!', '#']) -> pd.DataFrame:
    """Extract gene annotation data from a SOFT file."""
    gene_metadata = filter_content_by_prefix(file_path, prefixes_a=prefixes, unselect=True, source_type='file',
                                             return_df_a=True)
    return gene_metadata[0]


def get_gene_mapping(annotation: pd.DataFrame, prob_col: str, gene_col: str) -> pd.DataFrame:
    """Process gene annotation to get mapping between gene names and probes."""
    mapping_data = annotation.loc[:, [prob_col, gene_col]]
    mapping_data = mapping_data.dropna()
    mapping_data = mapping_data.rename(columns={prob_col: 'ID', gene_col: 'Gene'})
    mapping_data['ID'] = mapping_data['ID'].astype(str).str.strip()
    mapping_data = mapping_data[mapping_data['ID'] != '']
    return mapping_data


def get_genetic_data_utf(file_path: str, marker: str = "!series_matrix_table_begin") -> pd.DataFrame:
    """Read the gene expression data into a dataframe with UTF-8 encoding"""
    # Determine the number of rows to skip
    with gzip.open(file_path, 'rt', encoding='utf-8') as file:
        for i, line in enumerate(file):
            if marker in line:
                skip_rows = i + 1  # +1 to skip the marker row itself
                break
        else:
            raise ValueError(f"Marker '{marker}' not found in the file.")

    # Read the genetic data into a dataframe
    genetic_data = pd.read_csv(file_path, compression='gzip', skiprows=skip_rows,
                               comment='!', delimiter='\t', encoding='utf-8',
                               on_bad_lines='skip')
    genetic_data = genetic_data.rename(columns={'ID_REF': 'ID'}).astype({'ID': 'str'})
    genetic_data.set_index('ID', inplace=True)

    return genetic_data


def extract_human_gene_symbols(text: str) -> List[str]:
    """
    Extract a list of likely human gene symbols from (often messy) GEO annotation text.
    Includes both canonical symbols and the C#orf# pattern (e.g., C10orf54).
    Excludes transcripts/predictions starting with NR_, XR_, LOC followed by digits, or LINC followed by digits.
    Filters out a few trivial lab terms (DNA, RNA, PCR, EST, CHR).
    """

    # Explanation:
    # (?!NR_|XR_|LOC\d+|LINC\d+)     Negative lookahead to exclude undesired prefixes.
    # (?: ...|... )                 Group of alternatives:
    #   [A-Z][A-Z0-9-]{1,9}         The basic pattern: start uppercase + up to 9 more uppercase letters, digits or dashes.
    #   C\d+orf\d+                  The special orf pattern (case-insensitive for "orf"?
    #                               Usually official symbol is 'orf' in lowercase, so let's keep it as is).
    #
    # \b Word boundaries to ensure we capture whole tokens.
    pattern = (
        r"\b"
        r"(?!NR_|XR_|LOC\d+|LINC\d+)"
        r"(?:[A-Z][A-Z0-9-]{1,9}|C\d+orf\d+)"
        r"\b"
    )

    if not isinstance(text, str):
        return []

    candidates = re.findall(pattern, text)

    # Exclude trivial lab terms
    exclude_simple = {"DNA", "RNA", "PCR", "EST", "CHR"}
    filtered = [c for c in candidates if c not in exclude_simple]

    # Deduplicate in the order found
    return list(dict.fromkeys(filtered))


def apply_gene_mapping(expression_df: pd.DataFrame, mapping_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert measured data about gene probes into gene expression data.
    If a probe maps to n genes, each gene gets expression / n. Then we sum across all probes for each gene.

    Parameters:
    expression_df (DataFrame): A DataFrame with gene expression data, indexed by 'ID'.
    mapping_df (DataFrame): A DataFrame mapping 'ID' to 'Gene', with 'ID' as a column.

    Returns:
    DataFrame: A DataFrame with summed gene expression values, indexed by 'Gene'.
    """
    mapping_df = mapping_df[mapping_df['ID'].isin(expression_df.index)].copy()
    mapping_df['Gene'] = mapping_df['Gene'].apply(extract_human_gene_symbols)

    # Count genes per probe and expand to one gene per row
    mapping_df['num_genes'] = mapping_df['Gene'].apply(len)
    mapping_df = mapping_df.explode('Gene')
    # Empty list becomes NaN after explode, which should be dropped
    mapping_df = mapping_df.dropna(subset=['Gene'])
    mapping_df.set_index('ID', inplace=True)

    # Merge and distribute expression values
    merged_df = mapping_df.join(expression_df)
    expr_cols = [col for col in merged_df.columns if col not in ['Gene', 'num_genes']]
    merged_df[expr_cols] = merged_df[expr_cols].div(merged_df['num_genes'].replace(0, 1), axis=0)

    # Sum expression values for each gene
    gene_expression_df = merged_df.groupby('Gene')[expr_cols].sum()

    return gene_expression_df


def normalize_gene_symbols_in_index(gene_df: pd.DataFrame) -> pd.DataFrame:
    """Use gene synonym information extracted from the NCBI Gene database to normalize gene symbols in dataframe index,
    and aggregate rows with same normalized symbol.
    """
    with open("./metadata/gene_synonym.json", "r") as f:
        synonym_dict = json.load(f)
    gene_df.index = gene_df.index.str.upper().map(lambda x: synonym_dict.get(x))
    gene_df = gene_df[gene_df.index.notnull()]
    gene_df = gene_df.groupby(gene_df.index).mean()

    return gene_df


def preview_df(df: pd.DataFrame, n: int = 5, max_items: int = 200) -> Dict[str, Any]:
    """Preview DataFrame contents with limited number of items."""
    # Get the dictionary of the first n rows
    data_dict = df.head(n).to_dict(orient='list')

    # If the dictionary has more than max_items, truncate it
    if len(data_dict) > max_items:
        truncated_dict = {k: data_dict[k] for k in list(data_dict.keys())[:max_items]}
        return truncated_dict
    else:
        return data_dict





def save_preprocessed_cohort(expression, clinical, out_data_file,
                             out_gene_data_file, out_clinical_data_file,
                             json_path, disease, cohort, note=""):
    """Save expression and unmodified clinical values separately.

    Both inputs have sample IDs in rows. Clinical missingness never removes a
    sample from expression data; trait selection is a later curation step.
    """
    if not expression.index.is_unique or not clinical.index.is_unique:
        raise ValueError("sample identifiers must be unique")
    if not expression.columns.is_unique or not clinical.columns.is_unique:
        raise ValueError("column names must be unique")
    genes = expression.apply(pd.to_numeric, errors="raise").replace(
        [np.inf, -np.inf], np.nan)
    genes = genes.loc[:, genes.isna().mean() <= 0.20]
    if genes.shape[1] == 0:
        raise ValueError("no genes remain after missing-expression filtering")
    genes = genes.loc[genes.isna().mean(axis=1) <= 0.05]
    genes = genes.fillna(genes.mean())
    if genes.empty or genes.isna().any().any():
        raise ValueError("no complete expression matrix remains")
    for path in (out_data_file, out_gene_data_file, out_clinical_data_file, json_path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    genes.to_csv(out_data_file, index=True)
    genes.to_csv(out_gene_data_file, index=True)
    clinical.to_csv(out_clinical_data_file, index=True)
    with FileLock(json_path + ".lock"):
        records = json.load(open(json_path)) if os.path.isfile(json_path) else {}
        records[str(cohort)] = dict(disease=disease, cohort=cohort,
            is_usable=True, is_gene_available=True, sample_size=len(genes),
            clinical_columns=list(map(str, clinical.columns)),
            clinical_missingness_preserved=True, note=note)
        with open(json_path, "w") as fh:
            json.dump(records, fh, ensure_ascii=False, indent=2)
    return genes
