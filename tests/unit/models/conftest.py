import pytest


@pytest.fixture
def mm(monkeypatch):
    """comfy.model_management on a device with float64 (supports_fp64), where the DyPE embedders compute their
    tables."""
    import comfy.model_management

    monkeypatch.setattr(comfy.model_management, "supports_fp64", lambda device=None: True)
    return comfy.model_management
