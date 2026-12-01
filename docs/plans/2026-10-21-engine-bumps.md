# Engine digest bumps: `propose`, the AMI rule, and the first bump

**Goal.** `scripts/bump_engines.py check` (3ecc110) reports which pins in `src/gpubox/engines.lock.json` would change. This plan makes the script build the bump as well: the new lock entry, the Ray freeze, and the diff. It also checks every region and picks the AMI by rule. The first real bump, Ray v1.5.0 to v1.5.2, then lands through it.

**Spec.**
- `docs/specs/2026-10-11-gpubox-design.md:74`: propose digests, refresh them on rebuilds, work out the AMI from the CUDA version, and follow part 2's per-image rules (`sagemaker-build-vs-reuse.md:32-37`). A bump lands only after its T2s pass.
- `gpubox-design.md:114`: the AMI follows the CUDA major. CUDA 12 uses `al2-ami-sagemaker-inference-gpu-3-1`. CUDA 13 uses only `al2023-ami-sagemaker-inference-gpu-4-1`.

**Facts read today (2026-10-21, read-only).**
- `check` reports:
  - ray-cpu and ray-cuda have v1.5.2 (`d64aac35b963…`, `2747303247c5…`).
  - vllm has v2.7 (`b5aef3f25171…`), and its v2.6 tag was rebuilt.
  - The other three entries are unchanged.
- Ray v1.5.2's labels say Ray 2.59.0 and CUDA 12.9.1, built 2026-10-20 (v1.5.0 was built 2026-10-08). The changelog stops at v1.5.0, so v1.5.2 is a patch rebuild.
- vLLM v2.7 is vLLM 0.31.1, with CUDA 13.0.2.
- DescribeImages finds all 6 pinned digests and all 3 proposed ones in us-west-2's registries (from the lock's `regions`).
- The DLC catalog:
  - It has no `vllm-server/` YAML for v2.7 yet.
  - Its Ray YAMLs list only the floating `-v1` tag.
  - Its files have a `cuda:` field and no AMI field.

**The AMI rule: a two-row table, not a read.**
- **Source.** The SageMaker API's `ProductionVariant.InferenceAmiVersion` lists gpu-2 and gpu-2-1 at driver 535 / CUDA 12.2, gpu-3-1 at 550 / 12.4, and gpu-4-1 at 580 / 13.0. The same text is in the installed botocore model (checked) and in https://docs.aws.amazon.com/sagemaker/latest/dg/container-nvidia-compliance.html.
- **The rule.**
  - Keep the pinned AMI while the CUDA major stays the same. tei-cuda is cu129 on gpu-4-1 on purpose, so one endpoint config holds both it and vLLM (`tests/unit/test_images.py:11`).
  - On a major change, use `AMIS = {"12": gpu-3-1, "13": gpu-4-1}`.
  - With no row for the new major, report "AMI check needed" and refuse to write.
- **Why not a read.**
  - The catalog has no AMI field.
  - The image's `NVIDIA_REQUIRE_CUDA` accepts driver 535 even for cu130 (forward compatibility), which the spec excludes.
  - AWS lists only 4 GPU AMIs, and the list rarely changes.
- **Test.** A unit test holds the table to botocore's `ProductionVariantInferenceAmiVersion` enum.

**Constraints.**
- **AWS is read-only:** only `sts:GetCallerIdentity`, `ecr:DescribeImages` and anonymous public-ECR reads. Never create, tag or delete.
  - The `sm.session(read_only=True)` profile can assume admin, so the script itself calls nothing else.
  - On an AWS error, print only the error code.
- **No new account IDs, ARNs or profiles in git.**
- **Docker probes run locally with `--network none`.** Remove the images this run pulled, and leave the ones already there (spike A's rule).
- **Real tests only:** no `unittest.mock`, moto or Stubber.
  - Unit tests cover the pure functions. Real runs check the registry and docker parts.
  - `make lint` and `make test` pass before each commit.
- **Smallest change.** Reuse `check_entry`, `probe_engines.label_version`, spike A's `tests/spike/ds/image_probe.py`, `ds.docker`/`ds.image_present`, and `tests.t2_select`. `propose` never commits.

---

## Task 1: `check` reads every region and picks the AMI

Files: `scripts/bump_engines.py`, `tests/unit/test_bump_engines.py`, `docs/specs/2026-10-11-gpubox-design.md:74`, `docs/verification.md:36`.
- **Regions.** For each region in `regions` (us-east-1 included), call `describe_images(registryId=regions[r].get(acct, acct), repositoryName=repo, imageIds=[{"imageDigest": d}])` on the proposed digest. Record `regions: {region: "present" | <error code>}`. The text output says "missing in <region>".
- **AMI.**
  - Add `AMIS`, with the doc cited in one comment.
  - Add the pure `ami_for(pinned_ami, old_major, new_major)`. It returns None for CPU, the pinned AMI when the major holds, otherwise `AMIS.get(new_major)`.
  - `verdict` puts the proposed AMI in `"ami"`. "AMI check needed (CUDA x -> y)" is only for a major with no row.
- **Spec line 74.** Change it to say:
  - New digests come from the registry's tags in the pinned series, not the catalog, because the catalog lags and lists floating tags only.
  - The CUDA major is read from the image (the tag's `cuNNN`, else `CUDA_VERSION`), then the rule above applies.
- **Tests.**
  - cu129 on gpu-4-1 stays.
  - 12 to 13 gives gpu-4-1, and 13 to 12 gives gpu-3-1.
  - 14 gives None, and so does CPU.
  - Every `AMIS` value and every lock `ami` is in botocore's enum.
- **Acceptance.**
  - Unit tests and lint pass.
  - A real `check` gives today's verdicts, with both regions present for all six entries.
  - The proposed AMIs equal the pinned ones.

## Task 2: `propose <entry>... [--write]`

Files: `scripts/bump_engines.py`, `tests/spike/ds/image_probe.py`, `tests/unit/test_bump_engines.py`, `tests/unit/test_contract.py:117`, `docs/verification.md:36`.
- **Per entry.** Run `check_entry`.
  - Skip an unchanged entry and say so.
  - Refuse one that is unresolved, missing in a region, or without an AMI, and give the reason.
  - Otherwise build the new entry from `check`'s newest tag:
    - `uri`: the same repo with the new digest.
    - `tag`: the new tag.
    - `version`: the image label via `label_version` (`ray`, `vllm-server`) where a public mirror exists. Otherwise the pure `version_from_tag(old_tag, old_version, new_tag)`: the number run at the old version's index (TEI's 2nd, HF vLLM's 1st).
    - `ami`: from Task 1.
  - Refuse a TEI version move: `TEI_TAG`/`TEI_COMMIT` in `probe_engines.py` must move by hand first.
- **Ray, the way spike A made it.**
  - Pull `public.ecr.aws/deep-learning-containers/ray@<digest>` if it is absent.
  - Run `image_probe.py` as `test_a_ray_images.probe` does, then remove the image if this run pulled it.
  - `image_probe.py` gains `thirdparty`: the `*.dist-info` names under Ray's `thirdparty_files`. The 2.59.0 wheel has colorama 0.4.6 and psutil 7.2.2 there.
  - From the probe:
    - The freeze file: two header lines (line 1 names the new digest and `bump_engines.py propose, <date>`), then the sorted freeze.
    - `python`: major.minor.
    - `platform`: `x86_64-<manylinux_max minus _x86_64>`.
    - `thirdparty`: the sorted `name==version` list (pure `thirdparty(names)`: names lowercased, `_` turned into `-`).
  - Assert that the freeze's `ray==` equals the label version.
- **Diff.** Print a `difflib` unified diff of the lock and of each freeze.
- **Lock edit.** The pure `lock_edit(text, key, new, as_of)` keeps the hand layout.
  - Inside the entry's `"<key>": {...}` span, replace `"<field>": <old json>` with the new value for each changed field, and set `as_of`.
  - Self-check: the parsed result equals the old lock, except that entry and `as_of`.
- **`--write`.** Write to the working tree only, never git. Then print:
  1. The files that still name the old digest or tag (`git grep -l`, minus the records `docs/spikes`, `docs/plans`, `docs/research`, `docs/progress.md`, `tests/spike`).
  2. The ids from `tests.t2_select.main(["--base", "HEAD"])`, with: "CPU entries: run with `-m 'aws and not aws_gpu'`. A GPU entry also needs the aws_gpu tests on its image, and the human decides that run."
  3. For vllm, `probe_engines.py write`, since `vllm.json` comes from the pinned image.
- **`test_contract.py:117`.** Read the pins through `vendor.engine_freeze(images.engine(key))`, not spike A's JSON. Otherwise it checks the old image after a bump.
- **Tests.**
  - `lock_edit` on the real lock: only that entry's lines change, and editing back restores the file byte for byte.
  - The `freeze_text` header passes `test_each_rays_freeze_names_that_entrys_image_digest`'s check.
  - `thirdparty(["psutil-7.2.2.dist-info", "Typing_Extensions-4.0.dist-info"])`.
  - `version_from_tag` on the TEI and HF vLLM tags.
- **Acceptance.**
  - `propose ray-cpu ray-cuda` prints the v1.5.0 to v1.5.2 diffs, with Ray 2.59.0 and the same AMI.
  - `git status` and `docker images` are unchanged afterwards.
  - `propose vllm` prints 0.30.0 to 0.31.1.
  - Unit tests and lint pass.

## Task 3: the first bump, Ray v1.5.0 to v1.5.2

- **Steps.**
  - On a branch, run `propose ray-cpu ray-cuda --write`, or `ray-cpu` alone (see the decision below).
  - Say whether the freeze diff moves torch or the CUDA libraries.
  - Update what the listing names:
    - `tests/unit/test_images.py`: `RAY_TAGS` becomes v1.5.2, and the bumped keys leave the M0 byte-for-byte tie.
    - The lock's `source` sentence: Ray now comes from `propose`, not M0.
    - The spec map's Ray tags.
  - `make lint` and `make test` pass.
- **CPU T2s.**
  - Run `ids=$(… python -m tests.t2_select --base main)`.
  - Then run the Makefile's aws pytest command with `-m "aws and not aws_gpu" -n 6`, `GPUBOX_AWS_MAX_INSTANCES=6` and `$ids`.
  - Then run the verify sweep.
  - The seed data selects 46 tests for a lock change, plus the freeze's vendoring readers: about 3-5 h and a few dollars on ml.c6i.xlarge.
- **GPU T2s, ray-cuda only.**
  - `test_t2_ray_cuda.py` ($0.40-0.80) and `test_t2_train_gpu.py` ($0.10-0.20) on the one ml.g6.xlarge, about 45 min in all. These are the only aws_gpu tests on the Ray CUDA image.
  - The selector also names the vLLM and TEI GPU tests, because it sees the lock as one file. Those images don't change here, so they don't run.
- **Human decision.** ray-cuda can't land without those two GPU T2s. Its new digest has never run on a GPU, and the 2026-10-21 skip rule ("if it is already working…") covers proven images only.
  - (a) Bump ray-cpu alone and keep ray-cuda at v1.5.0. No test ties the two tags.
  - (b) Bump both and run the GPU pair, about $0.50-1.00.
  - Recommended: (b). It is cheap, and it keeps both images from the same release.
- **Acceptance.**
  - The T2s pass and the sweep leaves nothing.
  - Unit tests and lint pass.
  - `check` shows the bumped entries as unchanged.
  - A progress note is written.

---

## Left out
- **vLLM v2.7 (0.31.1).**
  - It can't land without the GPU T2 `test_t2_vllm.py` (about 85 min on g6, about $1.60). The p4d tensor-parallel T2 (about $25) runs only if asked.
  - It regenerates `vllm.json` (routes, args) and may need code.
  - Per the spec's support window, v2.6 is out of support now, and its tag was rebuilt.
  - It needs its own plan, and the human decides whether to take it.
- **DLC catalog and Ray changelog reads.** The registry is the source (Task 1's spec edit).
- **TEI version moves, and per-entry T2 selection** in `tests/t2_select.py`.
- **`propose` in CI or on a schedule**, and commits or PRs from it.
