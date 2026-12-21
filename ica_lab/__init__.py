"""ica_lab: independent component analysis and blind source separation from first principles."""
from ._base import ICAResult
from .fastica import fastica
from .infomax import infomax
from .jade import jade
from .jointdiag import joint_diagonalize, off
from .metrics import amari_index, match_sources, sir_db
from .sobi import amuse, sobi
from .whitening import whiten

METHODS = {
    "fastica": fastica,
    "fastica_deflation": lambda X, **kw: fastica(X, algorithm="deflation", **kw),
    "infomax": infomax,
    "jade": jade,
    "amuse": amuse,
    "sobi": sobi,
}


def separate(X, method="fastica", **kwargs) -> ICAResult:
    """Dispatch to one of the algorithms by name."""
    try:
        fn = METHODS[method]
    except KeyError:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}") from None
    return fn(X, **kwargs)


__all__ = [
    "ICAResult", "fastica", "infomax", "jade", "amuse", "sobi", "whiten",
    "joint_diagonalize", "off", "amari_index", "match_sources", "sir_db",
    "separate", "METHODS",
]
__version__ = "1.0.0"
