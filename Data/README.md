# The results this pipeline reports

The cohorts the analysis starts from are the GEO and TCGA transcriptomes linked
in the repository README. What is kept here is what the pipeline reported from
them: the regulators of each disease pair, and the mechanistic account written
for it.

    reported_factors.csv               the regulators reported on the curated scaffold
    denovo_reported_factors.csv        the regulators reported without a catalogue
    denovo_shared_target_enrichment.csv   their shared targets against two references
    interpretations/                   one mechanistic account per disease pair
    denovo_interpretations.jsonl       the same for the de novo route

## reported_factors.csv

Twelve regulators for each disease pair carried forward, one row per regulator.

    pair                          the two diseases
    regulator                     transcription factor
    direction                     concordant or discordant coupling
    recurrence                    fraction of the pair's patient-group combinations
                                  in which the regulator cleared the 90th percentile
                                  of its tissue-matched background
    recur_fold                    that fraction over the 0.10 expected by chance
    n_combinations                patient-group combinations available for the pair
    median_agreement              median agreement of the regulator's target weights
                                  across those combinations
    background_percentile         where that median falls in the regulator's own
                                  tissue-matched background
    n_targets                     targets recorded for the regulator in CollecTRI
    tissue_pairing                the two tissues compared
    agreement_top100              overlap of the pair's 100 leading regulators
    agreement_top12               the same for its 12 leading regulators, both
                                  measured between two group-disjoint halves
    tissue_generality_percentile  how ordinary the regulator is for these tissues,
                                  computed with the two diseases held out
    share_of_pairs_reporting      fraction of reported pairs listing this regulator

## denovo_reported_factors.csv

The regulators retained where each network was inferred from expression alone.
One row per regulator and disease pair, with the genes the two independently
inferred regulons share.

    median_jaccard                overlap of the two regulons
    background_percentile, bg_n   that overlap against the same regulator's overlaps
                                  among unrelated disease pairs, and how many were
                                  available
    p, q_within_pair              empirical probability, corrected within the pair
    n_shared_targets, shared_targets   the genes both regulons assign to the regulator
    nes_a, nes_b                  motif enrichment of the regulon in each network

`denovo_shared_target_enrichment.csv` tests those shared targets against the
targets CollecTRI records for the same regulator and against ReMap ChIP
evidence, with a null that permutes regulator identity between regulons of
comparable size.

## interpretations/ and denovo_interpretations.jsonl

The mechanistic interpretation of each reported disease pair, written by the
biologist agent from the regulators above and the evidence retrieved for them:
one JSON file per pair on the curated-scaffold route, and one line per pair on
the de novo route. Each gives the shared programme, the factors carrying it,
its role in either disease, a verdict, the strength of support with the PMIDs
relied on, and an experiment that would falsify it. These are hypotheses; none
has been tested experimentally. The agent's `caveats` field, which comments on
the statistics rather than the biology, is not included.

## intermediate/

The summary tables from which the curated-scaffold results above are read.

    groups.csv               the 663 patient groups: disease, the clinical trait
                             that defines the group and its level, and the tissue
                             sampled. A group is named disease/trait/level; where
                             a trait defines groups in more than one cohort of a
                             disease, the later cohorts carry a suffix
    factors.csv              the 837 transcription factors scored, with the
                             number of targets each has on the scaffold
    factor_recurrence.csv    for each reported pair and factor: recurrence,
                             median agreement, and the tissue-generality
                             percentile used to exclude tissue-generic factors
    permutation_test.csv     the disease pairs tested: recurrence strength,
                             ranking agreement, and their probabilities under
                             permuted disease labels (q_joint < 0.05 gives the
                             reported pairs)
    permutation_draws.npz    the permuted values each tested pair was compared with
    disease_pairs.csv        all cross-disease pairs: median network similarity
                             and number of combinations

`02_curation/disease_opentargets_map.csv` gives the Open Targets identifier
used for each disease label.
