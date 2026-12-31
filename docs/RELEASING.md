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
   - `extension.json` must be valid JSON, with `api_version` matching the
     range in the README's "Gufo compatibility".
   - Every included Gufo header must be public. Since 0.2.0 the sources include
     no experimental or family header (check with `grep -rn 'ext/experimental\|ext/families' src`)
     and link no `gufo::qwen_family`.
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
   - Send the whole fixture again without `max_tokens`. Also check
     `response_format` json and text, the `stream=true` done event, a committed
     realtime buffer, and `gufo transcribe` on a short clip with no options.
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
   - While no tagged Gufo release carries the API floor, the entry's notes and
     the pull request say that it needs a Gufo built from `main`.
   - Verify the author. A registry pull request is a submission, not a
     listing.

## Releases that add models (0.2.0 and later)

After a measured commit, only regular Markdown files, each model's
`benchmarks.json`, the `artifacts/bench.json`, `artifacts/charts/*.svg` and
`samples/` beside it (for example `docs/dots-scribe-mini/artifacts/bench.json`)
and the `version` field of `extension.json` may change. The registry compares
the trees of the measured and the released commit path by path and rejects
anything else. That includes a new JSON file under `docs/artifacts/` and the
model's own config `docs/<model>/bench.json`, which is not the exempt
`artifacts/bench.json`: fix the config before measuring, not after. So:

- The 0.2.0 numbers for the dots models live in `QUALITY.md` as tables, and
  their receipts stay outside the repository. Do not add artifact JSON after
  the freeze.
- Every `TODO-RESULTS` and `TODO-BENCH` marker must be gone from the README and
  `QUALITY.md` before the digest is computed. Run `grep -rn 'TODO-' README.md
  docs` on a clean clone.
- Each model has its own `docs/<model>/benchmarks.json` with a distinct
  `model.id`. List all three paths in the release's `benchmarks`, and record
  the extension on every subject run as `vibevoice_asr=VERSION@REVISION`.
  Measure with `model-bench` from the Gufo release the numbers are
  reported for.
- Check that the build reads none of the exempt files: no `include()` of a
  Markdown file, no generated source from one.
- The registry entry's `classes` name every model id of `extension.json`, one
  per provider here: `vibevoice-asr`, `dots-scribe-mini` and `dots-scribe`.

Never edit a merged release in place. A fix gets a new source commit, a new
version and a new reviewed release. Recompute the digest after the final
source change; local untracked files alter the tree digest too.

## Gufo revisions

| Release | Gufo it was built with | Extension API | GPU run of this repository's build |
|---|---|---|---|
| 0.2.0 | Gufo v0.45.0 (`3b440f24`), also built and installed on main `80fa31892f3c` | 0.3.138 (main: 0.3.147) | yes for all three models on v0.45.0; on main only a dots.scribe-mini 10 s clip; results in `QUALITY.md`; the sources declare only the API floor `>= 0.3.110` |
| 0.1.5 | Same source as 0.1.4, manifest only | 0.3.117, not rebuilt | none; declares only the API floor `>= 0.3.110` so later Gufo revisions accept it |
| 0.1.4 | gufo-org/gufo main at `e9410e0c` | 0.3.117 | See the 0.1.4 release notes for request recovery and AMI results |
| 0.1.3 | gufo-org/gufo main at `c543aa52` | 0.3.114 | See the request recovery checks in the 0.1.3 release notes |
| 0.1.2 | gufo-org/gufo main at `e7b6c36e` | 0.3.110 | yes, `artifacts/release-gpu-check.json` |
| 0.1.1 | gufo-org/gufo commit `9c870733`, before #1869 and #1870 merged | 0.3.97 | none |
| 0.1.0 | gufo-org/gufo commit `0bbffa48`, before #1869 and #1870 merged | 0.3.84 | none |

0.1.0 and 0.1.1 were never listed in the registry and are not supported.

Keep the minimum tested API and declare no upper bound. The manifest
accepts every later Gufo. From 0.2.0 on, the sources use only public headers,
so a later Gufo should not break the build; if one does, a later release fixes
it. Releases before 0.2.0 used the experimental Qwen tokenizer header (0.1.4 was
registered with an upper bound). Updating the default flake pin does not
require raising the minimum.

For request-handling changes, run the contract and tokenizer tests with
the real model files. On one server, send `raw <|box_start|> markup` in
the prompt and then a valid recording. Repeat with `<|im_end|>` in the
language hint. Verify that each malformed request fails and that each
following transcription succeeds without a reload. Repeat with DFlash2.
Record the host version, response codes and output comparison. Keep the
recording and transcript private.
