"""Link released observations into PhysTwin's official 2D evaluator layout."""

import csv
import json
from pathlib import Path


sample = Path("/workspace/sample/data")
output = Path("/workspace/outputs/data")
with Path("/workspace/PhysTwin/data_config.csv").open() as source:
    cases = [row[0] for row in csv.reader(source)]


def link_or_check(destination, target):
    if destination.is_symlink():
        assert destination.resolve() == target.resolve(), destination
    elif destination.exists():
        assert destination.is_dir() == target.is_dir(), destination
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.symlink_to(target, target_is_directory=target.is_dir())


for case in cases:
    source_scene = sample / "different_types" / case
    human_scene = sample / "different_types_human_mask" / case
    eval_scene = output / "render_eval_data" / case
    with (source_scene / "split.json").open() as source:
        split = json.load(source)
    with (source_scene / "mask/mask_info_0.json").open() as source:
        mask_info = json.load(source)
    object_ids = [key for key, value in mask_info.items() if value != "hand"]
    assert len(object_ids) == 1, (case, mask_info)
    frame_count = split["frame_len"]
    color = source_scene / "color/0"
    object_mask = source_scene / "mask/0" / object_ids[0]
    human_mask = human_scene / "mask/0/0"
    for path in (color, object_mask, human_mask):
        assert len(list(path.glob("*.png"))) == frame_count, (case, path)
    link_or_check(eval_scene / "color/0", color)
    link_or_check(eval_scene / "mask/0", object_mask)
    link_or_check(eval_scene / "split.json", source_scene / "split.json")
    link_or_check(output / "different_types_human_mask" / case, human_scene)
    print(case, frame_count, object_ids[0], flush=True)
print(f"PASS: prepared {len(cases)} scenes for official 2D evaluation")
