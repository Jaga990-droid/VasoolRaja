"""Load safe demo document manifests without exposing evaluation answer keys."""
from pathlib import Path
from models.domain import CaseState

DATASET_ROOT = Path(__file__).resolve().parents[2] / 'demo_data' / 'source' / 'data'
RECOVEROS_DATASET_ROOT = Path(__file__).resolve().parents[2] / 'demo_data' / 'source' / 'RecoverOS_Dataset' / 'cases'
EVALUATOR_ONLY_NAMES = {'ground_truth.json'}


def _safe_document_manifest(case_dir: Path, corpus: str) -> list[dict]:
    documents: list[dict] = []
    for source in sorted(path for path in case_dir.rglob('*') if path.is_file()):
        if source.name.lower() in EVALUATOR_ONLY_NAMES:
            continue
        # A .pdf.txt file is the readable authoring source for a binary .pdf.
        # When both exist, expose only the real PDF to the production pipeline.
        if source.name.casefold().endswith('.pdf.txt') and source.with_suffix('').is_file():
            continue
        documents.append({
            'id': f"{case_dir.name}-{source.relative_to(case_dir).as_posix()}",
            'name': source.name,
            'size': source.stat().st_size,
            'metadata': {
                'source': 'supplied_dataset',
                'corpus': corpus,
                'relative_path': source.relative_to(case_dir).as_posix(),
            },
        })
    return documents

def make_demo_cases() -> list[CaseState]:
    """Create safe case manifests from raw supplied files only.

    The label-bearing master CSV and every ground_truth.json file are evaluator
    inputs and are intentionally never read on this production-facing path.
    """
    return [
        CaseState(
            case_id=case_dir.name,
            customer=f"Dataset case {case_dir.name}",
            documents=_safe_document_manifest(case_dir, 'recoveros'),
        )
        for case_dir in sorted(path for path in RECOVEROS_DATASET_ROOT.iterdir() if path.is_dir())
    ]
