"""Path configuration utilities for GEOAgent."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


class PathConfig(ABC):
    """Abstract base class for path configurations used in data analysis."""

    @abstractmethod
    def get_setup_code(self) -> str:
        """Generate Python code for setting up paths in the CodeExecutor namespace."""
        pass

    @abstractmethod
    def get_setup_prompt(self) -> str:
        """Generate the path setup section for the prompt."""
        pass


@dataclass
class GEOPathConfig(PathConfig):
    """Container for all path configurations used in preprocessing GEO data."""
    # Context identifiers
    trait: str
    cohort: str

    # Input paths
    in_trait_dir: str
    in_cohort_dir: str

    # Output paths
    out_data_file: str
    out_gene_data_file: str
    out_clinical_data_file: str
    json_path: str

    def get_setup_code(self) -> str:
        """Generate Python code for setting up paths in the CodeExecutor namespace."""
        return f"""# Path Configuration
from tools.preprocess import *

# Processing context
trait = "{self.trait}"
cohort = "{self.cohort}"

# Input paths
in_trait_dir = "{self.in_trait_dir}"
in_cohort_dir = "{self.in_cohort_dir}"

# Output paths
out_data_file = "{self.out_data_file}"
out_gene_data_file = "{self.out_gene_data_file}"
out_clinical_data_file = "{self.out_clinical_data_file}"
json_path = "{self.json_path}"
"""

    def get_setup_prompt(self) -> str:
        """Generate the path setup section for the prompt."""
        return f"""
1. Path Configuration
The following variables have been pre-configured in your execution environment,
to maintain consistent file organization:

Context Variables:
- trait: "{self.trait}"
  The disease label being processed; the stratification trait is selected later.
  Use this instead of hardcoding the trait name in your code.

- cohort: "{self.cohort}"
  The current cohort being processed.
  Use this instead of hardcoding the cohort name.

Input Paths:
- in_trait_dir: "{self.in_trait_dir}"
  The directory containing raw data of all cohorts for the current trait.

- in_cohort_dir: "{self.in_cohort_dir}"
  The directory containing raw data for the current cohort.

Output Paths:
- out_data_file: "{self.out_data_file}"
  Where to save the processed expression matrix (samples in rows, genes in columns).

- out_gene_data_file: "{self.out_gene_data_file}"
  Where to save the processed gene expression data.

- out_clinical_data_file: "{self.out_clinical_data_file}"
  Where to save the processed clinical data.

- json_path: "{self.json_path}"
  Where to save cohort metadata about data usability and quality.

2. Pre-executed Setup Code
The following code has been automatically executed to prepare your environment.
All functions from tools.preprocess have been imported and are ready to use.
You can use these variables and functions directly in your code without importing or defining them.

```python
{self.get_setup_code()}```
"""


@dataclass
class TCGAPathConfig(PathConfig):
    """Container for all path configurations used in preprocessing TCGA data."""
    # Context identifiers
    trait: str

    # Input paths
    tcga_root_dir: str

    # Output paths
    out_data_file: str
    out_gene_data_file: str
    out_clinical_data_file: str
    json_path: str

    def get_setup_code(self) -> str:
        """Generate Python code for setting up paths in the CodeExecutor namespace."""
        return f"""# Path Configuration
from tools.preprocess import *

# Processing context
trait = "{self.trait}"
cohort = "TCGA"

# Input paths
tcga_root_dir = "{self.tcga_root_dir}"

# Output paths
out_data_file = "{self.out_data_file}"
out_gene_data_file = "{self.out_gene_data_file}"
out_clinical_data_file = "{self.out_clinical_data_file}"
json_path = "{self.json_path}"
"""

    def get_setup_prompt(self) -> str:
        """Generate the path setup section for the prompt."""
        return f"""
1. Path Configuration
The following variables have been pre-configured in your execution environment,
to maintain consistent file organization:

Context Variables:
- trait: "{self.trait}"
  The disease label being processed; the stratification trait is selected later.
  Use this instead of hardcoding the trait name in your code.

Input Paths:
- tcga_root_dir: "{self.tcga_root_dir}"
  The root directory of the TCGA Xena dataset.

Output Paths:
- out_data_file: "{self.out_data_file}"
  Where to save the processed expression matrix (samples in rows, genes in columns).

- out_gene_data_file: "{self.out_gene_data_file}"
  Where to save the processed gene expression data.

- out_clinical_data_file: "{self.out_clinical_data_file}"
  Where to save the processed clinical data.

- json_path: "{self.json_path}"
  Where to save cohort metadata about data usability and quality.

2. Pre-executed Setup Code
The following code has been automatically executed to prepare your environment.
All functions from tools.preprocess have been imported and are ready to use.
You can use these variables and functions directly in your code without importing or defining them.

```python
{self.get_setup_code()}```
"""
