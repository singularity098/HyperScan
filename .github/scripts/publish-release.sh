#!/usr/bin/env bash
# Publishes files a CI run already built to GitHub Releases, which need no account to download from.
#
#   publish-release.sh "Linux=path/or/glob" "Windows=path/or/glob" ...
#
# On main it replaces the files of the rolling "dev" pre-release (and moves its tag to this commit), unless a
# newer build is already there. For a v* tag it makes that release, after checking the tag against the code's
# version. build.json (version, build, commit, channel) is uploaded last: apps' update checks read it.
#
# Needs: GH_TOKEN, GH_REPO, APP_NAME, APP_VERSION, APP_BUILD. Optional: APP_NOTES (extra text for the page).
set -euo pipefail
shopt -s nullglob

: "${GH_REPO:?}" "${APP_NAME:?}" "${APP_VERSION:?}" "${APP_BUILD:?}" "${GITHUB_SHA:?}" "${GITHUB_REF:?}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

labels=() files=()
for arg in "$@"; do
    label="${arg%%=*}" pattern="${arg#*=}"
    matches=($pattern)
    if [ "${#matches[@]}" -ne 1 ] || [ ! -f "${matches[0]}" ]; then
        echo "::error::$label: expected one file for '$pattern', found ${#matches[@]}" >&2
        exit 1
    fi
    labels+=("$label") files+=("${matches[0]}")
done
[ "${#files[@]}" -gt 0 ] || { echo "::error::nothing to publish" >&2; exit 1; }

case "$GITHUB_REF" in
    refs/tags/v*)
        tag="${GITHUB_REF#refs/tags/}" channel=release title="$APP_NAME $APP_VERSION"
        if [ "$tag" != "v$APP_VERSION" ]; then
            echo "::error::tag $tag doesn't match the version in the code, $APP_VERSION (expected v$APP_VERSION)" >&2
            exit 1
        fi ;;
    refs/heads/main)
        tag=dev channel=dev title="$APP_NAME dev build" ;;
    *)
        echo "::error::only main and v* tags are published, not $GITHUB_REF" >&2
        exit 1 ;;
esac

# The page starts with the direct download links
{
    for i in "${!files[@]}"; do
        echo "- ${labels[$i]}: https://github.com/$GH_REPO/releases/download/$tag/$(basename "${files[$i]}")"
    done
    echo
    if [ "$channel" = dev ]; then
        echo "Version $APP_VERSION · Build $APP_BUILD · Dev. The latest build of main, replaced by each new one."
    else
        echo "Version $APP_VERSION · Build $APP_BUILD"
    fi
    [ -z "${APP_NOTES:-}" ] || printf '\n%s\n' "$APP_NOTES"
} > "$work/notes.md"

printf '{"version": "%s", "build": %d, "commit": "%s", "channel": "%s"}\n' \
    "$APP_VERSION" "$APP_BUILD" "$GITHUB_SHA" "$channel" > "$work/build.json"

if [ "$channel" = dev ]; then
    if gh release view dev >/dev/null 2>&1; then
        # Runs can finish out of order: never replace a newer build with an older one
        published="$(gh release download dev --pattern build.json --output - 2>/dev/null |
            sed -n 's/.*"build": *\([0-9][0-9]*\).*/\1/p' || true)"
        if [ -n "$published" ] && [ "$published" -ge "$APP_BUILD" ]; then
            echo "::notice::build $published is already published: not replacing it with build $APP_BUILD"
            exit 0
        fi
        # (the built-in token's ref changes start no other workflow)
        gh api -X PATCH "repos/$GH_REPO/git/refs/tags/dev" -f sha="$GITHUB_SHA" -F force=true >/dev/null 2>&1 ||
            gh api -X POST "repos/$GH_REPO/git/refs" -f ref=refs/tags/dev -f sha="$GITHUB_SHA" >/dev/null
    else
        gh release create dev --prerelease --latest=false --target "$GITHUB_SHA" --title "$title" \
            --notes-file "$work/notes.md"
    fi
    gh release upload dev "${files[@]}" --clobber
    gh release edit dev --prerelease --draft=false --title "$title" --notes-file "$work/notes.md"
    # then the old build's files go
    keep=" build.json "
    for file in "${files[@]}"; do keep+="$(basename "$file") "; done
    gh release view dev --json assets --jq '.assets[].name' | while read -r name; do
        [[ "$keep" == *" $name "* ]] || gh release delete-asset dev "$name" --yes
    done
    gh release upload dev "$work/build.json" --clobber
else
    # a draft until everything is in it, so nobody sees half a release
    gh release view "$tag" >/dev/null 2>&1 ||
        gh release create "$tag" --draft --verify-tag --title "$title" --notes-file "$work/notes.md" --generate-notes
    gh release upload "$tag" "${files[@]}" --clobber
    gh release upload "$tag" "$work/build.json" --clobber
    gh release edit "$tag" --draft=false --latest
fi
