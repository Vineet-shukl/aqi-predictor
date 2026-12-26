# Static browser inference

This independently deployable demo runs the public historical PM2.5 random
forest on the visitor's device. It does not require a server, API key, model
runtime subscription, or Render deployment. It needs JavaScript and the
initial page/model download; it does not promise persistence or live air quality.

From the repository root with `requirements.txt` installed:

```sh
python -m deploy.static_browser.build --out /tmp/pm25-static
python -m http.server --directory /tmp/pm25-static 8000
```

The generated folder contains only the original interface assets, the fitted
forest's numerical parameters, public example and model evidence. It excludes
training rows, pickle, secrets and backend source. The FastAPI project remains
available for local API/reference tests. Static hosting must serve the generated
files from one directory, with relative links so subdirectory hosting works.
