"""Send a test request to the kestrel-churn managed online endpoint.

Runs in Azure Cloud Shell with the Python standard library only (no pip install).

Set two environment variables first. Copy both values from Azure Machine Learning studio:
the endpoint's Details tab shows the scoring URI, and the Consume tab shows the key.

    export ENDPOINT_URI="https://<endpoint-name>.<region>.inference.ml.azure.com/score"
    read -rs ENDPOINT_KEY && export ENDPOINT_KEY

Then run:

    python3 score_endpoint.py                     # downloads the lab's sample request
    python3 score_endpoint.py sample-request.json # or uses a local request file

Exit codes: 0 success, 1 request failed or unexpected response, 2 configuration problem.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

# Pinned to a release tag so a change on the default branch can't break a live lab.
REPO = "pluralsight-cloud/deploy-a-model-and-check-it-for-drift"
TAG = "v1.0.0"
SAMPLE_REQUEST_URL = f"https://raw.githubusercontent.com/{REPO}/{TAG}/data/sample-request.json"

TIMEOUT_SECONDS = 60


class ScoringError(Exception):
    """A problem the learner can act on. The message is printed without a traceback."""

    def __init__(self, message, exit_code=1):
        super().__init__(message)
        self.exit_code = exit_code


def read_config():
    uri = os.environ.get("ENDPOINT_URI", "").strip()
    key = os.environ.get("ENDPOINT_KEY", "").strip()
    where = {
        "ENDPOINT_URI": "the scoring URI from the endpoint's Details tab",
        "ENDPOINT_KEY": "the key from the endpoint's Consume tab",
    }
    missing = [name for name, value in (("ENDPOINT_URI", uri), ("ENDPOINT_KEY", key)) if not value]
    if missing:
        hints = " and ".join(where[name] for name in missing)
        raise ScoringError(
            f"Set {' and '.join(missing)} before running this script. "
            f"In Azure Machine Learning studio, copy {hints}.",
            exit_code=2,
        )
    if not uri.startswith(("https://", "http://")):
        raise ScoringError(f"ENDPOINT_URI must start with https:// (got {uri!r}).", exit_code=2)
    return uri, key


def load_request(path, url):
    """Return (payload bytes, description) from a local file, or download it."""
    if path:
        try:
            with open(path, "rb") as f:
                raw = f.read()
        except OSError as e:
            raise ScoringError(f"Can't read request file {path}: {e.strerror}.", exit_code=2) from e
        source = path
    else:
        try:
            with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as resp:
                raw = resp.read()
        except (urllib.error.URLError, OSError) as e:
            raise ScoringError(
                f"Can't download the sample request from {url} ({e}). "
                "Download it yourself and pass the file path instead.",
                exit_code=2,
            ) from e
        source = url
    try:
        payload = json.loads(raw)
        n_rows = len(payload["input_data"]["data"])
    except (ValueError, KeyError, TypeError) as e:
        raise ScoringError(
            f"{source} isn't a valid request. It needs an input_data object with columns, "
            "index and data.",
            exit_code=2,
        ) from e
    return raw, f"{n_rows} rows from {source}"


def score(uri, key, body):
    """POST the request. Return (status, reason, latency_ms, response text)."""
    request = urllib.request.Request(
        uri,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
    )
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as resp:
            status, reason, text = resp.status, resp.reason, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        status, reason, text = e.code, e.reason, e.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError) as e:
        raise ScoringError(
            f"Couldn't reach the endpoint ({getattr(e, 'reason', e)}). "
            "Check ENDPOINT_URI and that the deployment has finished provisioning."
        ) from e
    latency_ms = (time.perf_counter() - start) * 1000
    return status, reason, latency_ms, text


def churn_probabilities(text):
    """Extract one churn probability per row from the endpoint response.

    The model returns predict_proba rows, [p_stay, p_churn]. The response may be a bare list
    or {"predictions": [...]}, and may arrive JSON-encoded twice (HANDOFF Q12).
    """
    body = json.loads(text)
    if isinstance(body, str):
        body = json.loads(body)
    if isinstance(body, dict):
        body = body["predictions"]
    if not isinstance(body, list):
        raise TypeError("response is not a list of predictions")
    return [float(row[1]) if isinstance(row, list) else float(row) for row in body]


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Send a test request to the kestrel-churn endpoint."
    )
    parser.add_argument("request_file", nargs="?", help="local request JSON (default: download)")
    parser.add_argument("--request-url", default=SAMPLE_REQUEST_URL, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        uri, key = read_config()
        body, description = load_request(args.request_file, args.request_url)
        print(f"Endpoint: {uri}")
        print(f"Request:  {description}")
        status, reason, latency_ms, text = score(uri, key, body)
        print(f"Status:   {status} {reason}")
        print(f"Latency:  {latency_ms:.0f} ms")

        if status != 200:
            print(f"Response: {text[:1000]}")
            if status == 401:
                raise ScoringError("The endpoint rejected the key. Check ENDPOINT_KEY.")
            raise ScoringError("The request failed. Check the deployment logs in studio.")

        try:
            probabilities = churn_probabilities(text)
        except (ValueError, KeyError, TypeError, IndexError) as e:
            print(f"Response: {text[:1000]}")
            raise ScoringError(f"Unexpected response format ({e}).") from e

        print("\nRow  Churn probability")
        for i, p in enumerate(probabilities):
            print(f"{i:>3}  {p:.3f}")
        print("\nThe endpoint returned a prediction for every row.")
        return 0
    except ScoringError as e:
        print(f"Error: {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
