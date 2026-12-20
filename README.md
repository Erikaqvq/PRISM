<p align="center">
  <img src="assets/logo.PNG" alt="PRISM logo" width="120">
</p>

# PRISM

**Refracting Visual Representations into Traceable Semantic Evidence for Brain Visual Decoding**

Jiahe Li, Junru Chen, Jiayu Liu, Jada Li, Fanqi Shen, and Yang Yang

Accepted to KDD 2027 (Research Track, Cycle 1).

## Abstract

Decoding visual information from neural recordings promises insight into how the brain represents visual experience. Yet existing methods primarily map neural signals into implicit visual embedding spaces, leaving the multidimensional visual semantics conveyed by the viewed image largely uncharacterized. The inherent noise of neural recordings and the open-ended variability of language make unconstrained, fine-grained natural-language descriptions of visual content difficult to decode directly. We therefore introduce PRISM, a structured framework that bridges neural activity and language by progressively organizing visually grounded evidence across multiple semantic scales, culminating in natural-language descriptions. The resulting representations together form a semantic trace that makes each stage of the decoding process explicit and traceable. PRISM further serves as a plug-and-play language interface for downstream neural visual decoding tasks. Experiments demonstrate reliable recovery of semantic information about viewed images from EEG and MEG recordings, establishing semantic trace decoding as an interpretable approach to probing how visual content is represented in the brain.

## Resources

The implementation is available in [src](src), with [prompt templates](prompts) and [Python dependencies](requirements.txt).

## Included components

1. `src/eeg_preprocessing.py`: channel selection, event epoching, baseline correction, resampling, and train-fitted multivariate noise normalization (MVNN). Output layout: condition × repetition × channel × time.
2. `src/visual_embedding.py`: DINOv2-Large block-16 CLS embedding extraction (`dinov2_layer16`, 1024 dimensions).
3. `src/eeg_visual_alignment.py`: EEG encoder, visual projector, and symmetric contrastive alignment in a shared representation space.
4. `src/visual_to_66d.py`: ridge mapping from DINOv2 layer-16 visual embeddings to a 66-dimensional behavioral representation.
5. `src/eeg_to_66d.py`: readout fitted on aligned visual representations and applied to aligned EEG representations.
6. `src/semantic_prompting.py`: prompt-only builders for the two LLM-facing text steps. 
7. `src/wordnet_consensus.py`: noun-synset grounding and consensus WordNet path construction for generated concept guesses.
8. `prompts/`: standalone prompt templates for concept proposal and caption synthesis.

## Data interfaces

All paths are provided through command-line arguments and may be relative.

- Raw EEG session (`.npz`): `data` with shape `[channels, samples]`, `channel_names`, `channel_types`, scalar `sampling_rate`, and MNE-format `events` with shape `[n_events, 3]`.
- Preprocessed EEG (`.npz`): `eeg` with shape `[conditions, repetitions, 63, time]`, plus `condition_ids`, `channel_names`, and `times`.
- Image manifest: one image path per line, resolved relative to the manifest.
- Feature/target arrays: NumPy `.npy` matrices with matched row order.

## Citation

```bibtex
@inproceedings{li2027prism,
  title     = {Refracting Visual Representations into Traceable Semantic Evidence for Brain Visual Decoding},
  author    = {Li, Jiahe and Chen, Junru and Liu, Jiayu and Li, Jada and Shen, Fanqi and Yang, Yang},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1},
  year      = {2027},
  publisher = {Association for Computing Machinery},
  doi       = {10.1145/3862868.3871346}
}
```

DOI: [10.1145/3862868.3871346](https://doi.org/10.1145/3862868.3871346) (pending publication).
