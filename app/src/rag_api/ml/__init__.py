"""moks-rag's models (docs/ML.md "Models"). Every model has a rule fallback; a version is active
only if it beat its rule on held-out data; output older than 14 days means the rule; the owner
overrides per model (auto | rule | model), live. Models are trained by the rag-ml job, never in
rag-api, and stored as numpy arrays (no pickle). rag-api only loads the versions it may use and
reloads them without a restart.

- kinds.py      what a model kind is: its name, collections, and how serving loads its arrays
- artifacts.py  numpy arrays <-> bytes (np.savez_compressed / allow_pickle=False)
- registry.py   rag-api's side: the versions and overrides from the database, model-or-rule
- train.py      the job's side: register() applies the activation rule in one place
- job.py        python -m rag_api.ml (CronJob rag-ml): runs every trainer, one at a time
"""
