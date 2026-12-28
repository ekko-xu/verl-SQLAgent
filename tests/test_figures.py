import json
from math import sin
from xml.etree import ElementTree

from PIL import Image
from test_final_tables import fixture

from verl_sqlagent.eval.figures import PLOTS, figures
from verl_sqlagent.eval.panels import save
from verl_sqlagent.eval.tables import DEFAULT


def synthetic_charts(destination):
    z = fixture(DEFAULT)
    z.update(
        kind="synthetic_test",
        manifest="toy-fixture-only",
        hardware="synthetic",
        git="testcase",
        inputs=[],
        series={},
        m3={"arms": {}},
    )
    for j, a in enumerate(("2", "3")):
        arm = {
            "effective_steps": 80,
            "commit": "test",
            "validation": [
                {"step": i, "ex": 0.4 + 0.025 * j + 0.1 * sin(0.04 * i)} for i in range(20, 81, 20)
            ],
        }
        z["m3"]["arms"][a] = {"summary": arm}
        z["series"][a] = [
            dict(
                step=i,
                mean_turns=2 + j * 0.1 + sin(0.3 * i),
                format=0.9 + 0.08 * sin(i / 9 + j),
                entropy=0.021 + 0.01 * sin(0.1 * i + j),
                zero_var_group_ratio=(i + j) % 3 / 2,
                delta=0.006 + 0.003 * sin(0.25 * i + j),
                wall_s=30 + i / 4 + j,
                allocated_gib=12 + 0.03 * i + j,
                window_peak_mib=17000 + i * 40 - j * 700,
            )
            for i in range(1, 81)
        ]
    destination.mkdir(exist_ok=True, parents=True)
    path = destination / "test_stats.json"
    save(path, z)
    return figures(z, path, destination, scale=1)


def test_svg_png_and_statistics_share_the_same_provenance(tmp_path):
    meta = synthetic_charts(tmp_path)
    for tag in PLOTS:
        root = ElementTree.parse(tmp_path / f"{tag}.svg").getroot()
        assert json.loads(root.find("{*}metadata").text) == meta
        with Image.open(tmp_path / f"{tag}.png") as im:
            assert im.size == (int(root.attrib["width"]), int(root.attrib["height"]))
            assert json.loads(im.info["provenance"]) == meta
            assert all(x[0] < x[1] for x in im.getextrema())
