# Historical sim-to-real backends

The v4 and v7 directories preserve their source files byte for byte. Each contains
`archive_manifest.json` with the original Git revision and SHA-256 of every archived file.
The current wrapper dispatches explicit `legacy_v4` / `legacy_v7` configurations here.
These backends remain available for reproducing historical policies; new residual fitting
and inference live in the sibling `sim_to_real_wrapper/` directory.
