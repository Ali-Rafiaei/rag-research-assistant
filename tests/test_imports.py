import os
import subprocess
import sys
from pathlib import Path


def test_importing_the_app_needs_no_key_and_loads_no_model():
    # A new process, because other tests have already loaded the model in this one.
    env = {k: v for k, v in os.environ.items() if k != "GOOGLE_API_KEY"}
    code = (
        "import app; from paperqa import generate, index; "
        "assert index.get_embeddings.cache_info().currsize == 0; "
        "assert generate.get_client.cache_info().currsize == 0"
    )

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).parent.parent,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
