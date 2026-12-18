#!/usr/bin/env bash
# Download the pretrained weights from a pinned Hugging Face revision and verify them:
#   - cifar10_models/state_dicts/*.pt  (CIFAR-10 classifiers, needed for Tables 2 and 3)
#   - mnist/lenet_weights.pth          (LeNet MNIST classifier)
# Can be run from any directory.
set -euo pipefail

WEIGHTS_REVISION=15d6faa21348b3d726b3795f1c4c8029fdbb65e6
WEIGHTS_BASE_URL="https://huggingface.co/jvhs0706/GPM/resolve/$WEIGHTS_REVISION"
ZIP_FILE_NAME=gpm-pretrained-weights.zip
ZIP_SHA256=5664ec45ecda390ba475c80e08c05577990a2e227d913db2ba55689a366960e0
# The zip is stored in five parts (split -b 200M) and reassembled after download.
PARTS=(
  "205bdc78220d691737b06db5c7b2701923270723004955be0e50a5e35d98807a  $ZIP_FILE_NAME.part00"
  "fbe64d6e4846bdcddd4901a594feadee04692ad4e7600a05b1942e0d40497243  $ZIP_FILE_NAME.part01"
  "06c70f1c9bf4fd00b74db25f4f322c214c6fd389cbfd72a0c344ac25fdd441ae  $ZIP_FILE_NAME.part02"
  "1efe76279a41a7b6b7f8cde50e7480f152e3be9a76ad42a4db38c3558b13d4d5  $ZIP_FILE_NAME.part03"
  "6b6daf88717bd2aeecaeb9b22c13f2f4224f1e343317ed19eaadfc9261d93120  $ZIP_FILE_NAME.part04"
)

# work from the repository root (parent of this script's directory)
cd "$(dirname "$0")/.."

WEIGHT_CHECKSUMS=$(cat <<'EOF'
8d5c7e8d0383f660de7201d1b29c9964c0f4393394e6066460bee04a68f01173  cifar10_models/state_dicts/densenet121.pt
595235a14e4f88c13873deb2dbe481bdf3d3e8ccceccf7a9aa1f3a6deb8f59a1  cifar10_models/state_dicts/densenet161.pt
18781104b989701229c5df663c5aa009a425110e0da6f600faaca7b95301924e  cifar10_models/state_dicts/densenet169.pt
190ed2881ac6755eda62b17833d623b8052bd2e4693170fb64e78f632c34bcbb  cifar10_models/state_dicts/googlenet.pt
88439aa7b18e0272eb24f3c15436080b687fc7abb5a82baa84ec8d54645f0d30  cifar10_models/state_dicts/inception_v3.pt
fd3cfdec3a84fcb6918c7b579e8294b5d4b23789c2e4d9a92ef1ab1194587a9e  cifar10_models/state_dicts/mobilenet_v2.pt
72d30ca70e7d54e24a26628113604c40bc872eb8dc7a44f50ec58c3a1400f1b0  cifar10_models/state_dicts/resnet18.pt
74ac22b275f60824a78e371ca84662d60481da374056e510a3c323d40862ca6c  cifar10_models/state_dicts/resnet34.pt
af4a5794552d80db4554b1f6fe260bdd3357da77b0707d00a39cb206c2811b90  cifar10_models/state_dicts/resnet50.pt
b92b952ecd5337b132bbdd668e25974308e7733e9b4cb2fa8677591d21d5c0d1  cifar10_models/state_dicts/vgg11_bn.pt
bdc0bcff22b283688296765fa0db0f96783f46a4e16c2e7b85e3609890722234  cifar10_models/state_dicts/vgg13_bn.pt
9c10607463b05f9bf3b879eeb06f24e5ef80db2c25d7c3a0e642d6e4aa98cf5c  cifar10_models/state_dicts/vgg16_bn.pt
651231f5bcdbff1500e0b1bb65b6a5a474e7c58dd8c5838cd838d52a206da4aa  cifar10_models/state_dicts/vgg19_bn.pt
b404c0372097953e9110e9f80888bd1321a3f076a1fe26b35680c71928eaab33  mnist/lenet_weights.pth
EOF
)

missing_weights=()
while IFS= read -r entry; do
  weight="${entry##* }"
  if [ ! -e "$weight" ]; then
    missing_weights+=("$weight")
  elif ! printf '%s\n' "$entry" | sha256sum -c --status -; then
    printf 'Existing checkpoint differs from the archive: %s\nMove it aside to install the archived checkpoint.\n' "$weight" >&2
    exit 1
  fi
done <<< "$WEIGHT_CHECKSUMS"

if [ "${#missing_weights[@]}" -eq 0 ]; then
  echo "All weights are already installed and verified."
  exit 0
fi

work_dir=$(mktemp -d .gpm-weights.XXXXXX)
trap 'rm -rf -- "$work_dir"' EXIT

if [ -f "$ZIP_FILE_NAME" ]; then
  if ! printf '%s  %s\n' "$ZIP_SHA256" "$ZIP_FILE_NAME" | sha256sum -c -; then
    printf 'Move the invalid archive aside to retry: %s\n' "$ZIP_FILE_NAME" >&2
    exit 1
  fi
  archive="$ZIP_FILE_NAME"
else
  part_paths=()
  for entry in "${PARTS[@]}"; do
    part="${entry##* }"
    if ! printf '%s\n' "$entry" | sha256sum -c --status - 2>/dev/null; then
      echo "Downloading $part from Hugging Face..."
      part_path="$work_dir/$part"
      wget "$WEIGHTS_BASE_URL/$part" -O "$part_path"
      printf '%s  %s\n' "${entry%% *}" "$part_path" | sha256sum -c -
    else
      part_path="$part"
    fi
    part_paths+=("$part_path")
  done
  archive="$work_dir/$ZIP_FILE_NAME"
  cat "${part_paths[@]}" > "$archive"
  printf '%s  %s\n' "$ZIP_SHA256" "$archive" | sha256sum -c -
fi

unzip "$archive" "${missing_weights[@]}" -d "$work_dir"
for weight in "${missing_weights[@]}"; do
  mkdir -p -- "$(dirname "$weight")"
  mv -nT -- "$work_dir/$weight" "$weight"
done
sha256sum -c - <<< "$WEIGHT_CHECKSUMS"
echo "All weights downloaded and verified."
