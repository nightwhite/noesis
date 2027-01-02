#!/bin/sh
# Bind the chosen release name to this workflow's checked-out commit,
# including annotated tags. Query origin, not possibly stale local tags.
set -eu

die() { printf '%s\n' "$*" >&2; exit 1; }
[ "$#" = 1 ] || die "usage: $0 TAG"
tag=$1
case "$tag" in
    ''|v|*[!A-Za-z0-9._-]*) die "Invalid release tag: $tag" ;;
    v*) ;;
    *) die "Expected a v-prefixed release tag" ;;
esac
ref="refs/tags/$tag"
git check-ref-format "$ref" || die "Invalid release tag: $tag"
commit=$(git rev-parse --verify 'HEAD^{commit}')
refs=$(git ls-remote --exit-code origin "$ref" "$ref^{}") ||
    die "Cannot resolve existing remote release tag $tag"
# ls-remote returns both the tag object and its peeled commit for annotated
# tags; for a lightweight tag the advertised object is already the commit.
remote_commit=$(printf '%s\n' "$refs" | awk -v ref="$ref" '
    $2 == ref { base=$1; n++ }
    $2 == ref "^{}" { peeled=$1; p++ }
    END {
        if (n!=1 || p>1) exit 1
        print (p==1 ? peeled : base)
    }
') || die "Ambiguous remote release tag $tag"
[ "$remote_commit" = "$commit" ] ||
    die "Remote tag $tag resolves to $remote_commit, not the tested commit $commit"
version=$(sh scripts/noesis-cargo-version.sh)
[ "$tag" = "v$version" ] || die "Release tag $tag does not match Noesis package v$version"
printf 'Release tag %s resolves to tested commit %s\n' "$tag" "$commit"
