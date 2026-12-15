"""Shared identity / expression evaluation stack.

Member A owns this package. It provides three things:

1. ``evaluation.verify`` - checks that the identity recogniser and the
   expression classifier are fit for purpose (accuracy, EER, calibration,
   determinism, class-order integrity) before any anonymisation result is
   reported.
2. ``evaluation.joint`` - a method-agnostic paired evaluator: it consumes a
   manifest of original/anonymous image pairs produced by SimSwap, FALCO,
   NullFace or any future method and returns privacy / utility metrics with
   explicit denominators and failure buckets.
3. ``evaluation.protocol`` - the manifest schema and status vocabulary shared
   with the other modules.

Nothing here assumes a particular anonymisation method, and no metric here
conflates a cosine similarity with a classification accuracy.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
