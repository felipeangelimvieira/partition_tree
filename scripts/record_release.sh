#!/usr/bin/env bash
set -euo pipefail

tag=$1
source_sha=$2
if git show-ref --verify --quiet "refs/tags/$tag"; then
    test "$(git rev-parse "refs/tags/$tag^{commit}")" = "$source_sha"
    if gh release view "$tag" >/dev/null 2>&1; then
        exit 0
    fi
fi

flags=()
version="${tag#*-v}"
if [[ "${3:-}" == true || ("$tag" != partition_tree-py-v* && "${version%%+*}" == *-*) ]]; then
    flags+=(--prerelease)
fi
gh release create "$tag" --target "$source_sha" --generate-notes "${flags[@]}"
