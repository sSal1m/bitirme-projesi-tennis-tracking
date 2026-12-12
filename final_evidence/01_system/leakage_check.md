# Leakage check (whole-video split rule)

Method: manifest video_file/video_key per split; disk filename prefixes for wall. No data modified.

## Wall tennis
- Batch2/3 manifest videos: train=13, valid=2, test=0 distinct keys.
- Disk keys: train=26, valid=5, test=1.
- Overlap train&valid: 0 keys
- Overlap train&test: 0 keys
- Overlap valid&test: 0 keys
- Internet vs own (wall): batch2 manifest videos are internet downloads; batch3 videos are our own footage (eğitim_videoları). Both are in train except Target Training (internet, valid) and own …3171 (valid). Test split is the pre-existing 166 unlabelled images from a separate recording; no labels, NOT MEASURED.

## Table tennis
- Videos per split: test=2, train=9, val=1
- Videos appearing in >1 split: 0 
- All table videos are internet downloads (no own footage in labelled table splits).

## Verdict
- Wall: 0 overlapping keys on disk (see counts above). Table: 0 videos in multiple splits. No leakage detected by filename/key. For wall, original-split provenance of the oldest clips is recorded in docs/COLAB_TRAINING.md (train = one recording's clips, test = different recording); clip-level keys prevent the same file appearing twice, but same-session clips share conditions (documented, not hidden).
