# R720Outline field source verification

Use `R720OutlineBounded-field.sha256` for the combined field release. It covers the 14 solver files from FS22E2StructureBounded, the field profile and wrappers, supporting runtime modules, the raised costmap plugin and installer inputs. From the `woo_solution` directory or the extracted bundle root, run:

```sh
shasum -a 256 -c demo/R720OutlineBounded-field.sha256
```

`R720Outline.sha256` records the original frozen R720Outline solver. Verify that historical file against the tree at `744d0bbabb7876ebab432e6dd316fd160d9bac7e`. Both profiles run the combined sources in this package. R720Outline keeps the queue policy off. Select R720OutlineBounded with `TB4_RGB_RES=720 TB4_RESEARCH_PROFILE=R720OutlineBounded bash ~/tb4_demo/field.sh start-real`. It requires the no-prior mode and writes `structure_pair_retire: true` to the run arguments.

For a split installation, source `~/tb4_demo/demo/demo_env.bash` and run `python3 -B ~/tb4_demo/demo/verify_bounded_field.py --installed ubuntu` or use `--installed macos` on the Mac. The verifier checks the active Python module locations and bytes and the staged plugin sources. The installer scripts themselves can be verified in the extracted bundle.
