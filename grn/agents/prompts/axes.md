# Clinical trait selection

As a biomedical research team, we are preparing a cohort for gene regulatory
network analysis. A network will be estimated for each group defined by one
clinical trait. Review the recorded sample characteristics and select the most
appropriate variable for dividing the patients of the named disease.

## STEP 1. Identify the disease group

1. Determine which recorded values identify patients of the named disease.
   If controls or other diagnoses are present, give the variable and raw values
   that select the disease cases. If every sample is a case, leave the variable
   and values empty.
2. Distinguish the case-selection label from the trait used to divide cases.
   A control/disease label identifies the cases; it does not provide two groups
   within those cases. A previously extracted `trait` may instead describe a
   clinical classification within the disease. Use its recorded meaning.
3. Identify a recorded patient, subject or donor identifier, if available.
   Return its variable name in `patient_id_variable`; otherwise return "".
   This identifier is used to keep samples from one patient together, not as
   a stratification trait. TCGA participant barcodes are handled by the code.

## STEP 2. Select one clinical trait

1. Assess the recorded clinical variables for relevance to the disease,
   annotation quality, coverage and the sizes of the resulting patient groups.
   Select one clinically meaningful trait suited to this cohort and explain
   the choice briefly.
2. Candidate traits include age, sex, stage, severity, smoking history and
   clinically determined disease classifications. Evaluate them by the same
   criteria.
3. Select exactly one variable when a suitable split is available. Do not
   return several axes or combine age and gender into a joint trait. If none
   qualifies, return an empty `axes` list and explain the rejected variables.
4. Exclude technical variables, identifiers, expression-derived classifications,
   and outcomes or treatments determined after sampling. A constant variable,
   extensive missingness, or insufficient group sizes cannot define a split.
   Do not substitute a proxy for an unavailable clinical trait.

## STEP 3. Define the groups

1. Define at least two mutually exclusive levels of the selected trait.
   Each patient can belong to only one level. Do not invent missing values.
2. For categorical data, give the raw values belonging to each level. Collapse
   equivalent spellings. Never put the same raw value into two levels.
3. For age or another numerical variable, use explicit non-overlapping bounds,
   for example "<60" and ">=60". Compound bounds use "and", such as
   ">=40 and <60". Choose clinically interpretable boundaries with adequate
   group sizes; keep the definition independent of expression measurements.
4. A level requires the minimum sample count given below. Counts in the packet
   may include controls; judge the split within the disease group. Actual
   membership and counts are checked when the rules are applied. Apply the
   minimum independently to each level: retain any level meeting it, even
   when all other levels are below the minimum. Report the full level
   definitions, including levels below the minimum. If no level can meet the
   requirement, select another suitable variable or return no stratification trait.
5. For each unselected variable, give a short rejection reason. Use
   `not_selected` for an otherwise usable variable when another trait is chosen.

## Output

Return one JSON object and nothing else, with these keys:

```json
{
  "selection_policy": "single_trait",
  "disease": "<copied verbatim>",
  "cohort": "<copied verbatim>",
  "patient_id_variable": "<recorded identifier variable, or empty string>",
  "disease_group": {
    "variable": "<case-selection variable, or empty string if all are cases>",
    "values": ["<raw values identifying cases; empty if all are cases>"],
    "note": "<brief explanation>"
  },
  "axes": [
    {
      "axis": "<one short name, e.g. age, sex or stage>",
      "variable": "<recorded variable name verbatim>",
      "kind": "categorical | ordinal | numeric_binned",
      "levels": [
        {
          "level": "<short level label>",
          "values": ["<raw categorical values; empty for numeric bounds>"],
          "bounds": "<numeric bounds, or empty string>",
          "n": 0
        }
      ],
      "why": "<why this trait was selected based on clinical relevance and data quality>"
    }
  ],
  "rejected": [
    {
      "variable": "<recorded variable name verbatim>",
      "reason": "expression_derived | post_sampling | technical | no_contrast | sample_property | too_few | not_selected"
    }
  ]
}
```

The `axes` list contains zero or one item; a selected item has at least two
levels. Every recorded variable appears exactly once in `axes` or `rejected`.
Case-selection and identifier variables that are not the selected trait also
appear in `rejected`. Set `n` to the expected sample count for each level from
the available information.
