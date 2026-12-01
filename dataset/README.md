# External data

Most task families need nothing from here: FrameStream and GlyphStream are generated, and a family built with
`evovisualharness.Task.from_examples` carries its own images. Three families use external code or data, pinned in
`config/dataset/sources.json` and fetched into `.deps/` (git-ignored) by `scripts/setup/setup_dataset.py`:

| Family | Needs | Fetch |
|---|---|---|
| `babyvision`, the VISTA baselines | [VISTA](https://github.com/joshhhhhan/VISTA) `c97c354` (MIT): the BabyVision loader, official question text, answer extraction, exact match and LLM judge, and VISTA's own tools; [BabyVision](https://github.com/UniPat-AI/BabyVision) `7f92fd4`, with `data/babyvision_data.zip` unpacked | `python3 scripts/setup/setup_dataset.py --babyvision` |
| `cp26`, `heilbronn11` | [SkyDiscover](https://github.com/skydiscover-ai/skydiscover) `0d932b6`: the seed programs | `python3 scripts/setup/setup_dataset.py --discovery` |
| `beams2d`, `photonics2d`, `thermoelastic2d` | the `engibench` package | `pip install -e ".[discovery]"` |

Nothing from these sources is copied into the tree. To use an existing checkout instead, point `EVH_VISTA_ROOT`,
`EVH_BABYVISION_ROOT` or `EVH_SKYDISCOVER_ROOT` at it in `config/local.env`; VISTA's loader refuses a BabyVision checkout
at any other revision.
