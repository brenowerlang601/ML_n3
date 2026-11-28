import subprocess
import sys

import pytest

from src.config import caminho

NOTEBOOKS = ["01_eda.ipynb", "02_modelagem.ipynb", "03_avaliacao.ipynb"]


@pytest.mark.integracao
@pytest.mark.lento
@pytest.mark.parametrize("nome", NOTEBOOKS)
def test_notebooks_executam(nome, tmp_path):
    nb = caminho("notebooks") / nome
    assert nb.exists(), f"{nb} não existe"
    r = subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", str(nb),
         "--output-dir", str(tmp_path), "--ExecutePreprocessor.timeout=1800"],
        capture_output=True, text=True, cwd=caminho("notebooks"),
    )
    assert r.returncode == 0, r.stderr[-3000:]
