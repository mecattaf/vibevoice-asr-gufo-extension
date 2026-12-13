# Releasing

A release is proposed only after the exact source revision has been built and
installed the way users install it, served on the GPU, and scored against the
evidence in [QUALITY.md](QUALITY.md). Every number in the README, QUALITY,
the release notes and the registry pull request traces to a file under
[artifacts/](artifacts/).

GitHub writes for this repository use the authenticated `gh` CLI as
`mecattaf`. Before every write, run `gh api user --jq .login` and require that
exact login. Verify the resulting author after writing. A connected app or
another account is not a fallback.

## Checklist

1. **Evidence.** Write `docs/QUALITY.md` and the JSON artifacts from retained
   runs only.
   - Scrub host paths, host names and personal names from the artifacts.
   - Commit no audio, transcript or weight file. Artifacts carry scores,
     receipts and SHA-256 values.
2. **Source checks.**
   - Run Gufo's `tools/models/lock.py --check` on the repository.
   - `extension.json` must be valid JSON, with `api_version` equal to the
     floor in the README's "Gufo compatibility".
   - Every included Gufo header must be public, or listed there.
     `gufo/ext/families/qwen/text/tokenizer.hpp` is the one experimental
     header.
   - Every linked library must be declared, or listed in the README's "Build
     requirements".
   - The tree must hold no weights, compiled artifacts, credentials or
     unrelated files.
   - Runtime inference makes no network calls and starts no processes.
3. **Build and qualify the release tree.** On the qualification machine, in
   fresh directories:
   - Build the pinned host and the module: `nix build .#default` and
     `nix flake check`. Also build with `gufo extension install <tree> --yes`
     against that host's SDK, with `PKG_CONFIG_LIBDIR=$(nix build --print-out-paths .#aotriton)/lib/pkgconfig`.
   - `gufo diagnose --section extensions --json` must list `vibevoice-asr`
     as available.
   - Run the CPU tests from the README's "Tests". On the GPU, run
     `vibevoice_asr.attention_modes`, and `vibevoice_asr.tokenizer` with
     `GUFO_VIBEVOICE_MODEL` set.
   - Serve the installed module from that host on a private loopback port
     with the production configuration: context 73728, the defaults, and
     `--vibevoice-draft`. Send the overlap crop, the whole ES2004a fixture
     and the IS1009a holdout, with the post-call client's default prompt.
   - Score them as in QUALITY.md, compare the responses field by field with
     `artifacts/production-check.json`, and record
     `docs/artifacts/release-gpu-check.json`.
   - Re-run the DFlash2 parity check with `vibevoice_component_trace` on the
     300 s input: plain and drafted IDs must be identical.
4. **Commit and push `main`.**
   - Install by Git URL at that exact commit, with `gufo extension install
     <repository>@<commit>`. Then install offline from a fresh clone, in
     fresh directories.
   - Record `docs/artifacts/install-verification-<version>.json`: the commit
     tested, the module SHA-256, the Gufo commit and API, and the date.
   - Recording that file adds a commit. Repeat the install on the final
     commit, and record that result in the release notes rather than in the
     tree.
   - Compute the tree digest from a clean clone with the registry's
     `tools/registry.py digest`.
5. **Tag and release.**

   ```sh
   git tag -a vX.Y.Z -m "vibevoice_asr X.Y.Z"
   git push origin vX.Y.Z
   gh release create vX.Y.Z --title "vibevoice_asr X.Y.Z" --notes-file <notes>
   ```

   - The notes say what it is, the tested Gufo, the model and draft
     revisions, the hard numbers, the limits, and the install command with
     the full commit hash.
   - Mark a release that needs an unreleased Gufo as a pre-release.
   - Verify the tag and release author.
6. **Registry entry.** In the fork of `gufo-org/gufo-extension`, on a branch
   synced with upstream `main`, write `extensions/vibevoice_asr.json` with:
   - name `vibevoice_asr` and the public repository URL;
   - license expression `MIT AND Apache-2.0`;
   - maintainer `@mecattaf`;
   - version equal to `extension.json`;
   - the full commit hash and the exact tree digest;
   - the API floor;
   - platform `linux` only;
   - concise notes grounded in the retained evidence.

   Run `tools/registry.py index`, `check` and `verify vibevoice_asr`. All
   three must pass.
7. **Self-review, one pass,** against the registry's `REVIEW.md` and its
   review skill, with file and line evidence for each item. A finding that
   needs a source change means a new patch version (new commit, new tag, new
   digest), never a moved tag.
8. **Pull request.**
   - Rebase on upstream `main`, regenerate `index.json`, push to the fork,
     and open one pull request touching exactly
     `extensions/vibevoice_asr.json` and `index.json`.
   - While the floor names an unmerged Gufo change, open it as a draft that
     says so in its first line.
   - Verify the author. A registry pull request is a submission, not a
     listing.

Never edit a merged release in place. A fix gets a new source commit, a new
version and a new reviewed release. Recompute the digest after the final
source change; local untracked files alter the tree digest too.

## 0.1.0, gufo-org/gufo#1869 and the input sample rate PR

0.1.0 was built, installed as a module and CPU-tested against Gufo
`mecattaf/gufo` at `0bbffa48a26574c6dda931136a2190b6080b04b3`. That is
gufo-org/gufo#1869 with the input sample rate PR on top, at extension API
0.3.84.

**It has not run on a GPU.** QUALITY.md's numbers come from the same
provider code in its previous, combined module on a patched Gufo 0.41.0.

Before the registry pull request leaves draft:

1. Wait for both Gufo PRs to merge and for a Gufo release that carries them.
   Note its extension API revision; other change records can move it from
   0.3.84.
2. Make the source change, which is a patch release (0.1.1), not an edit of
   0.1.0, even when the number stays 0.3.84:
   - set `api_version` to that revision;
   - re-pin `flake.nix` to the merged gufo-org/gufo revision, and refresh
     `flake.lock`;
   - update the README's "Gufo compatibility" and "Install".
3. Repeat steps 3 to 7 above for 0.1.1 against that Gufo release, including
   the GPU qualification in step 3.
4. Point the draft registry entry at 0.1.1, and only then mark the pull
   request ready.

### 0.1.1 so far

Both Gufo PRs were rebased on gufo-org/gufo main, and #1869 answered its
review. `mecattaf/gufo` at `9c870733563bf9213aa84ac65cfc288ea50ea65c` is
#1869 with the input sample rate PR on top, extension API 0.3.97 there. The
review added `AsrRunner::DefaultNewTokens()` and
`TranscriptionResult::report_raw_model_text`, and the host now numbers
segments. 0.1.1 overrides the first (32,768 tokens), sets the second, raises
the floor to `>= 0.3.97` and pins that head in `flake.nix`. Steps 1 to 4
above still apply once the PRs merge: the floor and the pin move to the
merged revision, and 0.1.1 is tagged only then.
