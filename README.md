# Do monkeys and humans sort pictures into the same coarse categories?

Olga Henry, October to November 2026. Independent project.

## The question

Earlier work on human EEG (20 participants, Alljoined dataset, THINGS images) showed that a few coarse picture
properties can be read from posterior EEG of a person the model has never seen: whether the picture shows
something living, something worn on the body, food, something held in the hand, and so on. The confusions the
EEG readers made were systematic: clothing read as human body, straw read as plant, a beard read as an animal.

This project asks whether the same coarse categories, and the same confusions, exist in the visual cortex of
a different species looking at the same pictures.

## Data (open, not redistributed here)

- **Monkey:** THINGS Ventral Stream Spiking Dataset (TVSD), Papale, Wang, Self, Roelfsema, *Neuron* 2025.
  Two macaques, Utah arrays in V1, V4 and IT, about 22,000 THINGS images. G-Node, DOI 10.12751/g-node.hc7zlv,
  CC BY 4.0. We used the normalized multi-unit activity file (`THINGS_normMUA.mat`) for the main analysis and
  the single-trial files (about 58 GB per monkey) once, to build 10 ms time courses.
- **Human:** Alljoined EEG dataset (20 participants, THINGS images), the same 16,540 images as the monkey set.
  The human category matrix used for comparison is included as a small derived file
  (`derived/human_eeg_category_matrix_20261029.npz`).
- **Images and concepts:** THINGS database (things-initiative.org), `concepts.tsv` for the 1,854 concepts.

Scripts expect the data under a root given by the environment variable `TVSD_ROOT` (default in the code:
an external drive path). No raw data is in this repository.

## What was done, in order

Hypotheses were written down before each step; the journal with the numbers is kept separately.

1. **Category readers on the monkey** (`tvsd_categories.py`): the same 26 THINGS categories read from V1, V4
   and IT of monkey N, then monkey F (`tvsd_F_vs_N.py`). A 26 x 26 category confusion matrix per area.
2. **Comparison with human EEG** (`tvsd_matrices_side_by_side.py`, `tvsd_categories_compare.py`,
   `tvsd_key_graphs.py`): correlation of the monkey matrices with the human EEG matrix, and which concepts
   each brain lets into each category.
3. **Time course** (`tvsd_trials_pass1.py`, `tvsd_time_course.py`, `tvsd_vs_human_tc.py`): single-trial
   files read once into 10 ms windows; when each category becomes readable in each area; which monkey window
   resembles which human EEG window.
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
- The category matrices correlate across species at r 0.55 to 0.73 depending on the area, with reliability of
  the monkey matrix across image halves of 0.8 to 0.9.
- In the monkey, categories in IT become readable almost at once, between 40 and 90 ms. The category pattern of
  the second human EEG wave (260 to 300 ms) resembles the monkey's late IT pattern (r 0.71 on monkey N, 0.48
  on monkey F).
- Birds and insects sit closer to animals for the monkey than for humans. Snakes are not special in either.

## What did not hold up

- On monkey N, V1 was the area most similar to the human EEG matrix (0.66), which suggested that posterior EEG
  resembles early visual cortex. On monkey F the order reversed (IT 0.73, V1 0.50). So "human EEG is closest to
  V1" is not a general result. Only the IT and V4 similarity (0.55 to 0.73) is stable.
- "Body shape with a face" as the monkey's definition of living came from a few striking outliers. Averaged
  over the whole group of body-shaped objects, monkey and human scores are similar; the stable difference is
  hair, clothing and body parts, not body shape as such.
- Whether V1 reads birds late (a possible feedback signal) differed between the two monkeys.

## Limits

One laboratory and one recording series for both monkeys; monkey recording window ends at 199 ms; split-half
reliability estimated over 6 images per half; the number of clusters (8) is arbitrary; human EEG has 32
channels over 0 to 633 ms, the monkey has 190 to 265 IT channels over 0 to 200 ms.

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
