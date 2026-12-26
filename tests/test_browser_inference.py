"""Compare exported browser inference against the fitted Python reference."""

import json
import random
import subprocess
from datetime import date, timedelta

import joblib
import pytest

from deploy.static_browser.build import ROOT, build
from src.inference import predict_payload


def case(city, target, offsets, rng, complete=False):
    target = date.fromisoformat(target)
    history = []
    for days_ago in offsets:
        row = {
            "date": str(target - timedelta(days=days_ago)),
            "pm25": round(rng.uniform(0, 800), 2),
        }
        if complete:
            row.update(
                {
                    key: round(rng.uniform(0, max_value), 2)
                    for key, max_value in {
                        "pm10": 900,
                        "no": 100,
                        "no2": 100,
                        "co": 9,
                        "so2": 50,
                        "o3": 200,
                    }.items()
                }
            )
        history.append(row)
    rng.shuffle(history)
    return {"city": city, "date": str(target), "history": history}


@pytest.mark.parametrize("case_count", [76])
def test_export_and_match_reference(tmp_path, case_count):
    out = tmp_path / "site"
    build(out)
    model = joblib.load(ROOT / "models/pm25_model.joblib")
    meta = json.loads((ROOT / "models/metadata.json").read_text())
    sample = json.loads((ROOT / "reports/api_example.json").read_text())
    rng = random.Random(2026)
    cities = meta["cities"]
    payloads = [sample["request"]]
    for i in range(case_count):
        target = str(date(2015, 1, 17) + timedelta(days=i * 17))
        offsets = ([1], [1, 3, 7, 14, 59], list(range(1, 8)), list(range(1, 15)))[i % 4]
        payloads.append(case(cities[i % len(cities)], target, offsets, rng, i % 2 == 0))
    expected = [predict_payload(model, cities, meta["best_model"], p) for p in payloads]
    run = subprocess.run(
        [
            "node",
            "-e",
            """
      const fs=require("fs"), api=require(process.argv[1]);
      const model=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
      const cases=JSON.parse(fs.readFileSync(0,"utf8"));
      process.stdout.write(JSON.stringify(cases.map(p=>api.predict(model,p))));
    """,
            str(out / "inference.js"),
            str(out / "forest.json"),
        ],
        input=json.dumps(payloads),
        capture_output=True,
        text=True,
        check=True,
    )
    results = json.loads(run.stdout)
    assert results == expected
    assert results[0] == sample["response"]
    assert set(p.name for p in out.iterdir()) == {
        ".nojekyll",
        "demo-config.json",
        "forest.json",
        "index.html",
        "inference.js",
        "demo.js",
        "demo.css",
        "mark.svg",
    }
    assert (out / "forest.json").stat().st_size < 2_000_000
    assert 'href="./demo.css"' in (out / "index.html").read_text()
    assert 'fetch("/predict"' not in (out / "demo.js").read_text()
    assert (
        "your observations are not sent to a prediction server" in (out / "index.html").read_text()
    )


def test_browser_rejects_invalid_inputs(tmp_path):
    out = tmp_path / "site"
    build(out)
    run = subprocess.run(
        [
            "node",
            "-e",
            """
      const fs=require("fs"), api=require(process.argv[1]);
      const m=JSON.parse(fs.readFileSync(process.argv[2],"utf8"));
      const base={city:"Delhi",date:"2019-05-27",history:[{date:"2019-05-26",pm25:65}]};
      const invalid=[
        {...base,city:"Unknown"},
        {...base,history:[{date:"2019-05-25",pm25:65}]},
        {...base,history:[{date:"2019-05-26",pm25:-5}]},
        {...base,history:[...base.history,...base.history]},
        {...base,history:[{date:"2019-02-29",pm25:2}]},
        {...base,history:[{date:"2019-05-27",pm25:65}]},
        {...base,history:[{date:"2019-05-26",pm25:65,co:51}]},
      ];
      for(const input of invalid){
        let rejected=false;
        try{api.predict(m,input)}catch{rejected=true}
        if(!rejected)process.exit(1);
      }
    """,
            str(out / "inference.js"),
            str(out / "forest.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr
