#!/bin/bash
# Download CarDD and related datasets

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="$SCRIPT_DIR/data"

echo "📥 Downloading CarDD dataset..."
cd "$DATA_DIR/cardd"

# CarDD is distributed via GitHub releases
# Reference: https://github.com/Xiaolong-RAN/CarDD_domains
# For now, manually point to the dataset

echo "
CarDD Download Instructions:
1. Visit https://github.com/Xiaolong-RAN/CarDD_domains/releases
2. Download the CarDD-SourceDomain or CarDD-TargetDomain dataset
3. Extract to: $DATA_DIR/cardd

Alternatively, if you have access to the authors' direct link, download and extract there.
"

echo "✓ Setup complete. Download CarDD manually from the link above."
