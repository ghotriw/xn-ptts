#!/bin/bash
# Use the same release pipeline in Actions and in a disposable local clone.
set -euo pipefail
cd "$(dirname "$0")/.."
repo=ghotriw/xn-ptts
branch=koro-integration
ref=refs/heads/$branch
publish=false
case "${1:-}" in
  --publish) publish=true ;;
  ""|--dry-run) ;;
  *) echo "Usage: $0 [--dry-run|--publish]" >&2; exit 2 ;;
esac
[ "$#" -le 1 ] || exit 2

work=
if [ "${GITHUB_ACTIONS:-}" = true ]; then
  [ "$GITHUB_REPOSITORY" = "$repo" ] && [ "$GITHUB_REF" = "$ref" ] || exit 1
  source_sha=$GITHUB_SHA
  git config user.name "github-actions[bot]"
  git config user.email "41898283+github-actions[bot]@users.noreply.github.com"
else
  source_sha=$(git rev-parse "$ref")
  if $publish; then
    gh auth status --hostname github.com >/dev/null
    url=$(git remote get-url --push fork)
    case "$url" in
      "https://github.com/$repo.git"|"https://github.com/$repo"|"git@github.com:$repo.git"|"git@github.com:$repo") ;;
      *) echo "Expected fork to point to github.com/$repo" >&2; exit 1 ;;
    esac
    tip=$(git ls-remote --exit-code "$url" "$ref" | cut -f1)
    if [ "$tip" != "$source_sha" ]; then
      echo "Local $branch ($source_sha) and fork/$branch ($tip) differ. Reconcile them before publishing." >&2
      exit 1
    fi
  fi

  # Never stage files, switch branches, replace frameworks or create tags in the user's checkout.
  export CARGO_TARGET_DIR="$PWD/target/koro-release"
  work=$(mktemp -d)
  trap 'rm -rf "$work"' EXIT
  git clone -q --shared --single-branch --branch "$branch" . "$work/src"
  cd "$work/src"
  git switch -q --detach "$source_sha"
  if $publish; then
    git remote set-url origin "$url"
  else
    git config user.name "Koro dry run"
    git config user.email "dry-run@example.invalid"
  fi
fi

echo "Building $branch at $source_sha (publish=$publish)"
export PHONON_APPLE_TARGETS="aarch64-apple-ios aarch64-apple-ios-sim aarch64-apple-darwin aarch64-apple-ios-macabi"
export MACOSX_DEPLOYMENT_TARGET=15.0 IPHONEOS_DEPLOYMENT_TARGET=18.0
./ios/build-xcframework.sh
swift build --package-path ios/PhononTTS

export GH_REPO=$repo
version=$(python3 -c 'import tomllib; print(tomllib.load(open("Cargo.toml","rb"))["workspace"]["package"]["version"])')
N=0
if $publish; then
  # Include abandoned drafts and tags without releases. Fail closed on either lookup error.
  tags=$(git ls-remote --tags --refs origin "refs/tags/v$version-koro.*" | cut -d/ -f3)
  releases=$(gh api --paginate "repos/$repo/releases" --jq '.[].tag_name')
  N=$(printf '%s\n' "$tags" "$releases" | awk -v prefix="v$version-koro." '
    index($0, prefix) == 1 {
      n = substr($0, length(prefix)+1)
      if (n ~ /^[0-9]+$/ && n+0 > max) max = n+0
    }
    END {print max+1}')
fi
VERSION=$version-koro.$N
TAG=v$VERSION
checksum=$(swift package compute-checksum ios/PhononTTS/PhononCore.xcframework.zip)
python3 - "$VERSION" "$checksum" <<'PY'
import importlib.util, os, sys
version, digest = sys.argv[1:]
spec = importlib.util.spec_from_file_location("package_swift", "scripts/package-swift.py")
ps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ps)
ps.URL = f"https://github.com/{os.environ['GH_REPO']}/releases/download/v{{version}}/{ps.FRAMEWORK}"
old = ps.ROOT_MANIFEST.read_text()
note = ""
if ps.ROOT_HEADER in old:
    after = old.split(ps.ROOT_HEADER, 1)[1]
    lines = after.split("import PackageDescription", 1)[0].splitlines(keepends=True)
    if all(line.startswith("//") for line in lines):
        note = "".join(lines)
text = ps.release_manifest(version, digest, ps.SOURCES)
if ps.ROOT_HEADER not in text:
    sys.exit("the generated Package.swift has no header to put the fork comment under")
ps.ROOT_MANIFEST.write_text(text.replace(ps.ROOT_HEADER, ps.ROOT_HEADER + note, 1))
PY
swift package dump-package >/dev/null
git diff --stat
git switch -c "release/$TAG" "$source_sha"
git commit -q -m "Package.swift: pin the Koro pre-release framework (koro.${N})" \
  -m "The root manifest fetches PhononCore from this fork's ${TAG} release, built from ${source_sha}." \
  Package.swift

merge_pin() {
  git switch -q --detach "$1"
  git merge --no-ff -m "Merge release/$TAG into $branch" "release/$TAG"
  git tag -f "$TAG"
}

if ! $publish; then
  merge_pin "$source_sha"
  echo "Dry run passed. $TAG is a placeholder. No changes were published."
  exit 0
fi

# Create the draft before trying to push the tag. Only clean up our own draft.
archive=ios/PhononTTS/PhononCore.xcframework.zip
gh release create "$TAG" "$archive" --draft --prerelease --target "$source_sha" \
  --title "$TAG (Koro pre-release)" \
  --notes "PhononCore.xcframework built from $branch at $source_sha. Package.swift at this tag pins it."

cleanup() {
  # A dropped connection may hide a successful push. Keep the draft on uncertainty.
  local remote_tag
  if remote_tag=$(git ls-remote origin "refs/tags/$TAG") && [ -z "$remote_tag" ]; then
    gh release delete "$TAG" --yes || true
  else
    echo "Check $TAG before retrying. The tag may already be published." >&2
  fi
  if [ -n "${work:-}" ]; then rm -rf "$work"; fi
}
trap cleanup EXIT
gh release download "$TAG" --pattern PhononCore.xcframework.zip --dir uploaded
got=$(swift package compute-checksum uploaded/PhononCore.xcframework.zip)
want=$(grep -oE 'checksum: "[0-9a-f]{64}"' Package.swift | grep -oE '[0-9a-f]{64}')
[ "$got" = "$want" ] || { echo "checksum mismatch: uploaded $got, pinned $want"; exit 1; }

inputs='^(ptts/|ptts-ffi/|ptts-coreml/|ios/|Cargo\.toml$|Cargo\.lock$|\.github/actions/setup-rust/|\.github/workflows/koro-release\.yml$|scripts/(koro-release\.sh|package-swift\.py)$)'
base=$source_sha
for attempt in 1 2 3; do
  merge_pin "$base"
  # The lease also rejects a rewind. The new tip is always a direct child of base.
  if git push --atomic --force-with-lease="$ref:$base" origin "HEAD:$ref" "refs/tags/$TAG"; then
    if ! gh release edit "$TAG" --draft=false --prerelease; then
      echo "Tag pushed. To publish: gh release edit $TAG -R $repo --draft=false --prerelease" >&2
      exit 1
    fi
    echo "Published https://github.com/$repo/releases/tag/$TAG"
    trap - EXIT
    if [ -n "${work:-}" ]; then rm -rf "$work"; fi
    exit 0
  fi
  git fetch -q origin "$branch"
  base=$(git rev-parse FETCH_HEAD)
  changes=$(git diff --name-only --no-renames "$source_sha" "$base")
  if grep -E "$inputs" >/dev/null <<< "$changes"; then
    echo "Framework inputs changed. Build again from the latest $branch." >&2
    [ "${GITHUB_ACTIONS:-}" = true ] && exit 0
    exit 1
  fi
  if ! git merge-base --is-ancestor "$source_sha" "$base" ||
     ! git diff --quiet "$source_sha" "$base" -- Package.swift; then
    echo "History or Package.swift changed. Run again from the latest $branch." >&2
    exit 1
  fi
done
echo "Could not push after 3 attempts" >&2
exit 1
