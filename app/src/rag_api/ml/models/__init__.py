"""The model kinds, one module each: min_dense_score, fusion_weights, router, ranker.

Importing this package registers every kind (kinds.register_kind) and its trainer
(job.register_trainer). rag-api imports it too, to load the versions, so a model module must import
scikit-learn and LightGBM only inside its trainer (they are in the rag-ml image, not rag-api's) and
keep its `load` to numpy.
"""

from rag_api.ml.models import (  # noqa: F401, E402
    fusion_weights,
    min_dense_score,
    ranker,
    router,
)
