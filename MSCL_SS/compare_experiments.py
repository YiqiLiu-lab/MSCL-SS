"""Comparison/ablation entry; dataset-specific recipes are loaded automatically."""
from runtime import ensure_runtime
ensure_runtime()
from experiment import main

if __name__ == '__main__':
    main(comparison=True)
