# Third-review collection sources

These are byte-exact inspection copies of the new collection workers and the
specific reused collector versions. They retain their project-relative imports
and original configuration references; they are not a self-contained execution
environment. The unchanged selected-input GPU entry point is documented in
`../../reproduction/README.md`.

`MANIFEST.json` binds each file to its original source and SHA256. Earlier
inspection copies and the reproduction capsule are preserved. In particular,
the current explicit-mask adapter is copied here without replacing the earlier
historical inspection version. `hqq_quantize.py` is the pinned upstream source
for the grouping/index check; its license is `../upstream/hqq/LICENSE`.
