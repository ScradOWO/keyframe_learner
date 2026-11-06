#!/bin/sh
# Unpack the EMNIST letters and digits IDX files from datasets/emnist/gzip.zip into datasets/emnist/.
# Run from the repo root: sh scripts/extract_emnist.sh
set -e
cd datasets/emnist
for split in letters digits; do
  for part in train-images-idx3 train-labels-idx1 test-images-idx3 test-labels-idx1; do
    f="emnist-$split-$part-ubyte"
    [ -f "$f" ] || unzip -p gzip.zip "gzip/$f.gz" | gunzip > "$f"
  done
done
ls -l emnist-*-ubyte
