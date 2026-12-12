#!/usr/bin/env bash
# Downloads the official tiktoken vocabularies used by `grad prepare
# --tokenizer cl100k|o200k` (and train/generate/eval) into data/tiktoken/.
#
#   tools/fetch_tiktoken_vocab.sh
#
# Already-present files are left alone. Override the destination with
# GRAD_TIKTOKEN_DIR. The URLs and file names are the ones tiktoken 0.14
# pins in tiktoken_ext/openai_public.py.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
dest="${GRAD_TIKTOKEN_DIR:-$root/data/tiktoken}"
base="https://openaipublic.blob.core.windows.net/encodings"

mkdir -p "$dest"

for name in cl100k_base o200k_base; do
    target="$dest/$name.tiktoken"
    if [[ -s "$target" ]]; then
        echo "present: $target"
        continue
    fi
    echo "fetching $name -> $target"
    curl -fL --retry 3 -o "$target.part" "$base/$name.tiktoken"
    mv "$target.part" "$target"
done

echo
echo "Done. Verify with:"
echo "  GRAD_TIKTOKEN_DIR=$dest ./build/grad prepare <corpus> --tokenizer cl100k"
