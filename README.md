# Deploy a Model and Check It for Drift

Files for the Pluralsight Hands-On Lab **Deploy a Model and Check It for Drift**. Follow the lab guide for the steps. These files support the lab and aren't a standalone tutorial.

In the lab you register a churn model for Kestrel Mobile, a fictional Australian telco, deploy it to an Azure Machine Learning managed online endpoint, and test it. You then run a notebook that sends traffic to the endpoint, measures drift with the Population Stability Index (PSI), separates genuine drift from a data-quality fault, and records a retraining decision.

## Contents

| Path | What it is | Where you use it |
|---|---|---|
| `model/kestrel-churn/` | MLflow model (scikit-learn logistic regression pipeline) | Registered in Azure Cloud Shell with `az ml model create` |
| `scripts/score_endpoint.py` | Sends a test request to the endpoint. Python standard library only | Azure Cloud Shell |
| `data/sample-request.json` | Three-customer request used by the Studio **Test** tab and `score_endpoint.py` | Studio, Cloud Shell |
| `data/*.csv` | Training reference, holdout, launch-week and month-later customer data | Notebook |
| `notebooks/drift-check.ipynb` | The drift-check notebook, with `# TODO (Task n)` cells for you to complete | Compute instance |
| `solution/drift-check.ipynb` | The completed notebook, if you get stuck | Compute instance |
| `infra/azuredeploy.json` | ARM template that creates the lab environment. The lab deploys it for you | Reference only |

## Get the files

Use the release tag the lab guide gives, so the files match the guide:

```bash
git clone --depth 1 --branch v1.0.0 https://github.com/pluralsight-cloud/deploy-a-model-and-check-it-for-drift.git kestrel
```

To download only the test script in Cloud Shell:

```bash
curl -fsSLO https://raw.githubusercontent.com/pluralsight-cloud/deploy-a-model-and-check-it-for-drift/v1.0.0/scripts/score_endpoint.py
```

## Requirements

- The notebook runs on the Azure Machine Learning compute instance kernel **Python 3.10 - SDK v2** with the packages it ships with. No `pip install` is needed.
- `score_endpoint.py` runs on Azure Cloud Shell's default Python 3. It needs the `ENDPOINT_URI` and `ENDPOINT_KEY` environment variables. Run `python3 score_endpoint.py --help` for details.
- The model's serving environment (`model/kestrel-churn/conda.yaml`) uses Python 3.12. Azure Machine Learning builds it when you deploy, so you don't install anything.

## Licence

MIT. See [LICENSE](LICENSE).
