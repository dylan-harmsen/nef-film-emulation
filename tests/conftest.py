import pytest
import torch


@pytest.fixture(scope="session")
def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
