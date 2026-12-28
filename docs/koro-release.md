# Koro pre-releases from a Mac

Use this when the Actions runner is unavailable. The Mac builds and verifies the package.
GitHub still hosts the Git refs and release asset. Both paths use `scripts/koro-release.sh`.

Use an Apple silicon Mac with full Xcode selected, Rust stable via rustup, Python 3.11+
and Git. The build installs any missing Rust targets for iOS, Simulator, macOS and
Mac Catalyst. Publishing also needs GitHub CLI (`gh auth login`), Git author settings
and push access to `ghotriw/xn-ptts` through the `fork` remote.

## Check the build

```sh
./scripts/koro-release.sh
```

This builds the committed local `koro-integration` tip in a temporary clone, even if
another branch is checked out. It verifies the Swift wrapper and manifest and tries
the release merge with a placeholder tag ending in `-koro.0`. The clone is removed on
exit. Rust build products are cached under `target/koro-release`.

## Publish

```sh
./scripts/koro-release.sh --publish
```

The local and remote integration tips must match. Resolve any divergence before
publishing. Check for an existing release or active workflow first to avoid building
twice. The script picks the next number from remote tags and releases, including drafts.
It uploads the archive to a draft and downloads it to check its checksum. It pushes
the merge and tag together, then publishes the pre-release. The pin branch stays local
to the temporary clone. Changes to framework inputs or the pin invalidate an ongoing
release. A docs-only update can be included by retrying the merge.

To update your checkout after publication, run the following from `koro-integration`.

```sh
git pull --ff-only fork koro-integration
```

If the push succeeded but publication failed, verify the draft and tag on GitHub.
Use the actual tag in the recovery command printed by the script. Keep the uploaded
archive because rebuilding can change the checksum.
