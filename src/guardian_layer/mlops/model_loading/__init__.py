"""Load a registered MLflow model by its flavor, for any classic ML library.

Shared by the Triton export (#144) and the comparison gate (#142): both need the
model's class probabilities, whatever library trained it.
"""
