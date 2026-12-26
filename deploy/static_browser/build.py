"""Build a static, browser-only version of the historical PM2.5 demo.

The public joblib artifact remains the reference model. Export its fitted
preprocessing and tree nodes as plain JSON; never ship pickle or training data
to the static host.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def export_model(model):
    preprocess = model.named_steps["preprocess"]
    forest = model.named_steps["model"]
    numeric = preprocess.named_transformers_["numeric"].named_steps["imputer"]
    city = preprocess.named_transformers_["city"]
    names = list(preprocess.get_feature_names_out())
    expected = ["numeric__" + name for name in numeric.feature_names_in_]
    expected += ["city__city_" + name for name in city.categories_[0]]
    if names != expected or city.drop_idx_ is not None:
        raise ValueError("The fitted preprocessing layout changed")
    if numeric.strategy != "median" or not np.isfinite(numeric.statistics_).all():
        raise ValueError("Expected finite fitted median values")
    if forest.n_outputs_ != 1 or forest.n_features_in_ != len(names):
        raise ValueError("Unexpected fitted forest")
    trees = []
    for estimator in forest.estimators_:
        tree = estimator.tree_
        # Each node: leaf prediction as float, or [feature, threshold, left, right].
        nodes = []
        for i in range(tree.node_count):
            if tree.children_left[i] == -1:
                nodes.append(float(tree.value[i, 0, 0]))
            else:
                nodes.append(
                    [
                        int(tree.feature[i]),
                        float(tree.threshold[i]),
                        int(tree.children_left[i]),
                        int(tree.children_right[i]),
                    ]
                )
        trees.append(nodes)
    return {
        "schema": 1,
        "numeric_features": numeric.feature_names_in_.tolist(),
        "medians": numeric.statistics_.tolist(),
        "cities": city.categories_[0].tolist(),
        "trees": trees,
    }


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
    )


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    source = ROOT / "app/web"
    metadata = json.loads((ROOT / "models/metadata.json").read_text())
    example = json.loads((ROOT / "reports/api_example.json").read_text())
    model = export_model(joblib.load(ROOT / "models/pm25_model.joblib"))
    if metadata["cities"] != model["cities"]:
        raise ValueError("City metadata differs from fitted encoder")
    config = {
        "sample": example["request"],
        "sample_actual_pm25": example["actual_pm25"],
        "sample_note": example["note"],
        "cities": metadata["cities"],
        "model": {
            key: metadata[key]
            for key in (
                "best_model",
                "train_date_min",
                "train_date_max",
                "test_date_min",
                "test_date_max",
                "n_train",
                "n_test",
                "comparison",
            )
        },
    }
    write_json(out / "demo-config.json", config)
    write_json(out / "forest.json", model)
    for name in ("demo.css", "mark.svg"):
        shutil.copyfile(source / name, out / name)
    shutil.copyfile(Path(__file__).with_name("inference.js"), out / "inference.js")
    html = (source / "index.html").read_text()
    html = html.replace(
        '<meta charset="utf-8">',
        '<meta charset="utf-8">\n'
        '<meta http-equiv="Content-Security-Policy" '
        "content=\"default-src 'self'; object-src 'none'; base-uri 'none'; "
        "form-action 'none'\">",
    )
    html = html.replace(
        '<link rel="canonical" href="https://aqi-predictor-ehlp.onrender.com/">', ""
    )
    html = html.replace("/demo-assets/", "./").replace('href="/"', 'href="./"')
    html = html.replace(
        '<script src="./demo.js" defer></script>',
        '<script src="./inference.js" defer></script>\n<script src="./demo.js" defer></script>',
    )
    html = html.replace(
        'href="/docs">API docs</a>',
        'href="https://github.com/Vineet-shukl/aqi-predictor#readme">API source</a>',
    )
    html = html.replace(
        "Historical model, not a live AQI service.</strong>",
        "Historical model, not a live AQI service.</strong> Forecasts run on your device; "
        "your observations are not sent to a prediction server. An internet connection is "
        "needed to load the page and trained model initially.",
    )
    (out / "index.html").write_text(html)
    js = (source / "demo.js").read_text()
    start = js.index("  const version=++state.requestVersion,controller=")
    end = js.index("\n});", start)
    js = (
        js[:start]
        + """  const version=++state.requestVersion;
  try{
    const data=window.BrowserPM25.predict(state.forest,payload);
    if(version!==state.requestVersion)return;
    renderResult(data,mode);status("Forecast calculated on your device. See the model output.");
  }catch(err){if(version===state.requestVersion){emptyResult();
    status(err.message||"Forecast unavailable.",true);}}
  finally{setBusy(false);}"""
        + js[end:]
    )
    js = js.replace(
        '    const response=await fetch("/demo-config",{cache:"no-store"});',
        '    const [response,forest]=await Promise.all(['
        'fetch("./demo-config.json"),fetch("./forest.json")]);',
    )
    js = js.replace("    if(!response.ok)", "    if(!response.ok||!forest.ok)")
    js = js.replace(
        "    state.config=await response.json();",
        "    state.config=await response.json();state.forest=await forest.json();",
    )
    (out / "demo.js").write_text(js)
    (out / ".nojekyll").write_text("")
    print(f"Static demo built: {out} ({len(model['trees'])} trees)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    build(parser.parse_args().out)
