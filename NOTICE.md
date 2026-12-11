# Third-party data and models

mcp-ear's own code is MIT-licensed (see LICENSE). It uses or ships the following:

- **YAMNet** (Google Research, Apache License 2.0): sound-event model trained on AudioSet.
  The weights (`yamnet.h5`) are downloaded on first use from
  `storage.googleapis.com/audioset/yamnet.h5` and run with a numpy re-implementation of the
  network (`src/mcp_ear/yamnet.py`). The class list `src/mcp_ear/data/yamnet_class_map.csv`
  is copied from tensorflow/models (`research/audioset/yamnet`), Apache 2.0.
  AudioSet ontology: Gemmeke et al., "Audio Set: An ontology and human-labeled dataset for
  audio events", ICASSP 2017 (CC BY 4.0).

- **CREMA-D** (Cao, Cooper, Keutmann, Gur, Nenkova, Verma 2014, "CREMA-D: Crowd-sourced
  Emotional Multimodal Actors Dataset", IEEE Trans. Affective Computing), made available under
  the Open Database License (ODbL) v1.0 with contents under the Database Contents License.
  `src/mcp_ear/data/emotion_model.json` (logistic-regression coefficients and summary
  statistics) is a Produced Work derived from CREMA-D. The audio itself is not included.
  Training script: `training/train_emotion.py`.

- **Praat** (Boersma & Weenink), via the `praat-parselmouth` Python package (GPL-3.0), is an
  installed dependency used for voice-quality measures; it is not bundled in this repository.

- Psychoacoustic formulas follow Zwicker & Fastl, *Psychoacoustics: Facts and Models*
  (loudness, sharpness, roughness, fluctuation strength, annoyance), DIN 45692 (sharpness),
  ITU-R BS.1770 (LUFS), Aures (sensory pleasantness), de Jong & Wempe 2009 (syllable nuclei).
