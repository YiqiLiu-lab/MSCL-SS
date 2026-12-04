"""Single-model entry: python run_model.py --dataset pta --seed 43."""
from runtime import ensure_runtime
ensure_runtime()
from experiment import main

if __name__ == '__main__':
    main(comparison=False)
