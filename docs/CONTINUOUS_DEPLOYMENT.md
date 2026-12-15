# Continuous deployment — proposed extension (not implemented)

Stage 3 implements **continuous integration**: every push and pull request is tested automatically in
a clean environment. Continuous deployment would add an automatic, gated release step after CI. It is
documented here as a design only; the assignment allows unimplemented components to be explained, and
deploying infrastructure was out of scope.

## Proposed pipeline

```
push to main ──► CI job (implemented)          ──► CD stage (proposed)
                 • clean Python 3.12 env            1. Release gate
                 • unit + artifact tests               - all CI tests pass
                 • server smoke test                   - optional hf job passes
                 • JUnit results uploaded              - model metrics ≥ agreed thresholds
                                                    2. Deploy the Streamlit app
                                                    3. Post-deployment smoke test
                                                    4. Monitor and roll back if needed
```

1. **Release gate.** Deploy only from `main`, only after the `tests` job and the manual `hf` job pass.
   Add a model-quality gate: if `run_comparison.py` produces new results, block release when accuracy
   or macro-F1 falls below an agreed threshold (for example John's 90.5% / 85.9%). This is where
   *statistical* model evaluation joins the *functional* tests already in CI.
2. **Deployment target.** The simplest fit is Streamlit Community Cloud or a Hugging Face Space, both
   of which redeploy automatically from a GitHub branch. Because the app reads John's artifacts from
   the repository and downloads a pinned Hugging Face revision, the deployed app is the same code and
   model versions that CI tested.
3. **Post-deployment smoke test.** Reuse `scripts/smoke_test_server.py` logic against the public URL
   (health endpoint and page load), then one real prediction per model.
4. **Monitoring and rollback.** Log prediction counts, label distribution and HF score distribution
   (not message text, for privacy) and compare against the 2,000-row test distribution to detect data
   drift; alert when the share of low-confidence predictions rises. Roll back by redeploying the
   previous Git tag. Model changes would be versioned in the MLflow model registry rather than by
   replacing files.

## What would change in the repository

- A `deploy` job in `.github/workflows/ci.yml` with `needs: [tests]`, restricted to `main`, using a
  GitHub *environment* with required reviewers so a person approves each release.
- Git tags for releases, recorded alongside the MLflow run ID that produced the model metrics.
- No Docker or Kubernetes is required for this prototype's scale.
