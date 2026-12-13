# Method

CAPE separates slide indexing from question answering. Stage 1 builds a static
database once per slide. Stage 2 reuses that database for each question and
records the evidence gathered during its search.

## Stage 1: reusable slide database

1. Read the slide and build its thumbnail, tissue/QC mask, and multiresolution
   tile index.
2. Sample tissue/QC-filtered low-magnification ROI candidates with spatial
   coverage. In the real-slide configuration, MUSK supplies the primary
   suspiciousness ranking and CONCH adds semantic retrieval cues.
3. Select spatially diverse primary ROIs. Optional context coverage and
   morphology threshold policies retain additional ROIs in a shared candidate
   bank.
4. Prepare a global visual package from the thumbnail, tissue/artifact overlay,
   and primary-ROI montage. A visual model writes a slide-level registry and
   separately captions each primary ROI. Candidate-bank ROIs receive no Stage 1
   visual caption and are excluded from the primary montage.
5. Index linked 20x architecture crops and 40x detail patches. Optional StarDist
   features describe nuclei in primary-ROI 40x patches.
6. Export the database, slide registry, region-caption index, patch/crop index,
   morphology-candidate audit, and ROI-selection audit.

The database is independent of the later question. MUSK and CONCH scores are
selection or retrieval metadata; a high score does not establish a diagnosis.
Morphology concepts with a null admission threshold are audited but do not add
ROIs through the morphology policy.

## Stage 2: question-specific search

The controller organizes search into bounded diagnostic passes. It generates
legal actions, applies a rule gate, records each tool result, and reflects on
remaining evidence, uncertainty, and option conflict. The available tools are:

- **SlideLevelBrowse:** read the static registry. After a region search, a
  refreshed query-specific visual browse may combine the Stage 1 images with
  retrieved ROI views when the configuration enables it.
- **RegionSearch:** retrieve primary and candidate-bank regions using indexed
  text, concepts, morphology cues, and spatial information.
- **PatchInspect:** retrieve linked local crops and patches. When visual
  inspection is enabled, a visual model evaluates the question against their
  pixels and records supporting and contradicting findings, image quality,
  uncertainty, and option assessments.

The guided planner chooses only validated actions. A `FINISH` decision is gated
on pixel-grounded evidence and sufficient inspection coverage, or on an
explicitly sufficient refreshed visual browse. If no valid final decision is
submitted, a deterministic fallback composes an answer from accumulated
evidence. The controller may also stop with human review or budget exhaustion.

Each run writes `answer.json` and `evidence_bank.json`. These include the tool
trace and pass-level reflections. Retrieval scores, a static slide summary, and
unverified local-unit pointers should not be interpreted as a successful
question-specific visual inspection.

## Configuration boundaries

`rule_only` uses the deterministic planner and termination policy. `llm_guided`
enables the planner's supported `FINISH` decision. The legacy
`stage2.answer_head` field is retained for configuration compatibility and is
currently inert: finalization does not invoke a separate diagnostic answer
model through this field.

Real-slide inference needs the WSI, model files, external model implementations,
and a configured visual-model endpoint. A database may contain lazy crop
pointers into the original WSI, so retain access to that slide when reusing the
database. Query-time visual browsing requires the original runtime configuration.

## Mock mode

The default demo uses synthetic slide views, deterministic concept scores,
mock captions, and rule-based search. It demonstrates data formats and program
flow; it does not demonstrate diagnostic performance or reproduce real-slide
results. Real-slide runs should be checked for successful WSI reading and visual
inspection; fallback/mock QC warnings indicate that the corresponding outputs
are not real-image evidence.
