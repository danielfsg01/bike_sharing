'''Exporta o modelo treinado no formato que o app (features.py/app.py) espera.'''

import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib

PACKAGES = ['pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib', 'streamlit']


def export_artifact(
    model,
    features,
    scalers: dict,
    median_windspeed_by_season: dict,
    log_target: bool = True,
    metrics: dict | None = None,
    path: str = 'models/bike_model.joblib',
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            pass

    artifact = {
        'model': model,
        'features': list(features),
        'log_target': log_target,
        'scalers': scalers,
        'median_windspeed_by_season': {int(k): float(v) for k, v in median_windspeed_by_season.items()},
        'metrics': metrics or {},
        'versions': versions,
    }
    joblib.dump(artifact, path, compress=3)

    print(f'Modelo salvo em {path} ({path.stat().st_size / 1e6:.2f} MB)')
    print(f'Python usado no treino: {platform.python_version()}')
    print('\nCole no requirements.txt:')
    for pkg, ver in versions.items():
        print(f'{pkg}=={ver}')
