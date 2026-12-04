"""RLVR environment for ELT-Bench."""

import pandas as pd

# ELT-Bench's evaluation ran without pyarrow, where pandas keeps strings as Python objects. The training environment
# has pyarrow (tinker-cookbook needs it), and pandas would then switch to Arrow-backed strings on its own. Pin the
# storage, so the grader holds and compares text the same way in every environment.
pd.set_option("mode.string_storage", "python")
