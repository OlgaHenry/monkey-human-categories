# Do monkeys and humans sort pictures into the same coarse categories?

Olga Henry, October to November 2026. Independent project.

## The question

Earlier work on human EEG (20 participants, Alljoined dataset, THINGS images) showed that a few coarse picture
properties can be read from posterior EEG of a person the model has never seen: whether the picture shows
something living, something worn on the body, food, something held in the hand, and so on. The confusions the
EEG readers made were systematic: clothing read as human body, straw read as plant, a beard read as an animal.

This project asks whether the same coarse categories, and the same confusions, exist in the visual cortex of
a different species looking at the same pictures.

**Short answer:** as whole maps, no (agreement between the two species' concept partitions is near zero). For
three or four specific groups, yes: animals, food, clothing, and things worn on the head and body come out in
both brains without any labels. Where the two brains draw the line around "living" differs.

## Data (open, not redistributed here)

- **Monkey:** THINGS Ventral Stream Spiking Dataset (TVSD), Papale, Wang, Self, Roelfsema, *Neuron* 2025.
  Two macaques, Utah arrays in V1, V4 and IT, about 22,000 THINGS images. G-Node, DOI 10.12751/g-node.hc7zlv,
  CC BY 4.0. We used the normalized multi-unit activity file (`THINGS_normMUA.mat`) for the main analysis and
  the single-trial files (about 58 GB per monkey) once, to build 10 ms time courses.
- **Human:** Alljoined EEG dataset (20 participants, THINGS images). Its 16,540 training images are a subset
  of the roughly 22,000 images shown to the monkeys; all cross-species comparisons use only the shared images,
  summarized at the level of the 1,654 THINGS concepts present in both. The human category matrix used for
  comparison is included as a small derived file (`derived/human_eeg_category_matrix_20261029.npz`):
  a concept-averaged ERP matrix and the 26 x 26 category confusion matrix derived from it.
- **Images and concepts:** THINGS database (things-initiative.org), `concepts.tsv` for the 1,854 concepts.
- **Category labels:** the THINGS "top-down category (manual selection)" annotation (27 groups), plus a few
  derived groups (land animal without birds and insects, bird, insect, all clothing, body part). Category
  membership is an annotation choice, and some confusions reported below (beard read as animal, teddy bear read
  as animal) follow partly from where that annotation draws its lines.

**What a "reader" is.** A linear classifier (LDA) trained to tell one category from all others from the
brain response to a picture. For humans the features are posterior-channel ERPs over 0 to 633 ms, averaged per
concept, and the test is leave-one-participant-out. For the monkey the features are normalized multi-unit
activity (MUA) per array channel, so these are MUA decoders, not single neurons; reliability is estimated by
splitting the 12 images of each concept into two halves of 6. A category confusion matrix has the categories
as rows (which reader) and columns (which true category the pictures belonged to); cross-species correlations
are computed on the off-diagonal entries.

Scripts expect the data under a root given by the environment variable `TVSD_ROOT` (default in the code:
an external drive path). No raw data is in this repository.

## What was done, in order

Hypotheses were written down before each step; the journal with the numbers is kept separately.

1. **Category readers on the monkey** (`tvsd_categories.py`): the same 26 THINGS categories read from V1, V4
   and IT of monkey N, then monkey F (`tvsd_F_vs_N.py`). A 26 x 26 category confusion matrix per area.
2. **Comparison with human EEG** (`tvsd_matrices_side_by_side.py`, `tvsd_categories_compare.py`,
   `tvsd_key_graphs.py`): correlation of the monkey matrices with the human EEG matrix, and which concepts
   each brain lets into each category.
3. **Time course** (`tvsd_trials_pass1.py`, `tvsd_time_course.py`, `tvsd_vs_human_tc.py`): the 58 GB
   single-trial file of each monkey was processed in one pass into concept-averaged responses in 10 ms bins
   (the pass takes about an hour; the output is a few GB and is not in this repository); then when each
   category becomes readable in each area, and which monkey time bin resembles which human EEG time window.
4. **Clusters without labels** (`tvsd_brain_clusters.py`, `tvsd_vs_human_clusters.py`): let each brain group
   the concepts on its own, with no category names, and compare the groupings across species. This is the step
   that answers the question most directly.
5. **Summary figure** (`tvsd_summary_trees.py`): the two category matrices side by side, the category trees of
   both brains, and example pictures of what each brain puts into each category.

Human-side scripts (`t1_brain_categories.py`, `t1_brain_confusions_pics.py`, `t1_category_timecourse.py`)
produce the human matrices and picture sheets that the comparisons use.

## What held up (on both monkeys)

- The full category maps of the two species **do not agree** as a whole: whole-partition agreement between
  monkey IT clusters and human EEG clusters is near zero (adjusted Rand index 0.07 to 0.08).
- But **individual groups are shared**. With no labels at all, both brains separate animals, food, clothing,
  and things worn on the head and body. Concept overlap inside these groups is 4 to 7 times the permutation
  baseline.
- The two species **disagree on what counts as living**. For the monkey, anything with a body shape (a
  rocking horse, a gargoyle, a teddy bear) scores as an animal. For humans, hair, clothing and body parts are
  pulled into the living category too; for the monkey they are not.
- The category confusion matrices correlate across species at r 0.55 to 0.73 depending on the area
  (off-diagonal entries), against a split-half reliability of the monkey matrix of 0.8 to 0.9. A correlation
  expressed as a fraction of that ceiling, with a permutation p-value, is still to be added.
- In the monkey, IT decoding first exceeds the permutation baseline between 40 and 90 ms after picture onset
  (10 ms bins). Bins before about 70 ms are earlier than the usual IT response latency and may reflect
  binning or the normalization window; treat them as a caveat, not a result.
- Exploratory, and not consistent across animals: the category pattern of the second human EEG wave (260 to
  300 ms) correlates with monkey IT at 150 to 200 ms in monkey N (r 0.71) but only weakly in monkey F
  (r 0.48).
- Birds and insects sit closer to animals for the monkey than for humans.

## What did not hold up

- On monkey N, V1 was the area most similar to the human EEG matrix (0.66), which suggested that posterior EEG
  resembles early visual cortex. On monkey F the order reversed (IT 0.73, V1 0.50). So "human EEG is closest to
  V1" is not a general result. Only the IT and V4 similarity (0.55 to 0.73) is stable.
- "Body shape with a face" as the monkey's definition of living came from a few striking outliers. Averaged
  over the whole group of body-shaped objects, monkey and human scores are similar; the stable difference is
  hair, clothing and body parts, not body shape as such.
- Whether V1 reads birds late (a possible feedback signal) differed between the two monkeys.

## Limits

The two recordings are not the same experiment. The monkeys fixated while pictures were flashed briefly, and
the arrays sample receptive fields near the fovea; the human participants performed a different task with
different timing and the EEG integrates the whole visual field. One laboratory and one recording series for
both monkeys; monkey recording window ends at 199 ms, so "late IT" here means 150 to 200 ms; split-half
reliability estimated over 6 images per concept per half; the number of clusters (8) is arbitrary; human EEG
has 32 channels over 0 to 633 ms, the monkey has 190 to 265 IT channels over 0 to 200 ms. Still to document
before this is reusable: Alljoined version and preprocessing, TVSD trial inclusion criteria and the normMUA
normalization, environment file and random seeds, and the full numbers behind the "4 to 7 times baseline"
statement.

## Credits

The idea of coarse, cross-person picture categories in EEG, the decision to let the categories come from the
brain itself by clustering rather than from our labels, and the question about other species are mine. Cédric
Cannard (IACS) suggested generalized eigendecomposition as a way to find response patterns shared across people
without labels, and splitting animals into mammals, birds, insects and fish; both suggestions are used here.
Nicco Reggente (IACS) independently raised the point that categories should come from the brain. The work grew
out of a side analysis during the EEG Foundation Challenge 2026. Analysis code was written with an AI
assistant; every hypothesis, threshold and interpretation was set by me before the numbers were computed.

## License

MIT for the code. Figures CC BY 4.0. Data belong to their authors, see above.
