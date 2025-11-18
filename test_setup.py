"""Quick test to verify setup before running full experiments."""

import sys

def test_imports():
    """Test if all required packages are available."""
    print("Testing imports...")

    required = {
        'torch': 'PyTorch',
        'transformers': 'Transformers',
        'peft': 'PEFT (LoRA)',
        'sentence_transformers': 'Sentence Transformers',
        'datasets': 'HuggingFace Datasets',
        'numpy': 'NumPy'
    }

    missing = []
    for module, name in required.items():
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except ImportError:
            print(f"  ✗ {name} - MISSING")
            missing.append(module)

    if missing:
        print(f"\n❌ Missing packages: {', '.join(missing)}")
        print(f"\nInstall with: pip install {' '.join(missing)}")
        return False

    print("\n✓ All imports successful!")
    return True


def test_project_structure():
    """Test if project structure is correct."""
    print("\nTesting project structure...")

    import os
    required_files = [
        'config.py',
        'main.py',
        'models/__init__.py',
        'models/loader.py',
        'models/lora_manager.py',
        'retrieval/embedder.py',
        'retrieval/matcher.py',
        'training/trainer.py',
        'agent/executor.py',
        'agent/evaluator.py',
        'storage/interactions.py',
        'data_loaders/dataset_loader.py'
    ]

    missing = []
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✓ {file}")
        else:
            print(f"  ✗ {file} - MISSING")
            missing.append(file)

    if missing:
        print(f"\n❌ Missing files!")
        return False

    print("\n✓ All files present!")
    return True


def test_basic_config():
    """Test if config can be loaded."""
    print("\nTesting configuration...")

    try:
        from config import LoRARetrieverConfig
        config = LoRARetrieverConfig()
        print(f"  ✓ Config loaded")
        print(f"    - Base model: {config.base_model}")
        print(f"    - LoRA rank: {config.lora_rank}")
        print(f"    - Similarity threshold: {config.similarity_threshold}")
        return True
    except Exception as e:
        print(f"  ✗ Config failed: {e}")
        return False


def test_dataset_loading():
    """Test if datasets can be loaded."""
    print("\nTesting dataset loading...")

    try:
        from data_loaders import DatasetLoader
        print("  ✓ DatasetLoader imported")

        # Try loading small sample
        print("  → Loading 2 GSM8K examples...")
        examples = DatasetLoader.load_gsm8k(limit=2)
        print(f"  ✓ Loaded {len(examples)} examples")

        if examples:
            print(f"    - First task: {examples[0]['task'][:50]}...")

        return True
    except Exception as e:
        print(f"  ✗ Dataset loading failed: {e}")
        return False


def check_gpu():
    """Check GPU availability."""
    print("\nChecking GPU...")

    try:
        import torch
        if torch.cuda.is_available():
            print(f"  ✓ CUDA available")
            print(f"    - Device: {torch.cuda.get_device_name(0)}")
            print(f"    - Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        elif torch.backends.mps.is_available():
            print(f"  ✓ MPS (Apple Silicon) available")
        else:
            print(f"  ⚠ No GPU - will use CPU (slower)")
        return True
    except Exception as e:
        print(f"  ? Could not check GPU: {e}")
        return True  # Non-critical


def main():
    """Run all tests."""
    print("="*60)
    print("LoRA Retriever Setup Test")
    print("="*60 + "\n")

    tests = [
        ("Package imports", test_imports),
        ("Project structure", test_project_structure),
        ("Configuration", test_basic_config),
        ("Dataset loading", test_dataset_loading),
        ("GPU availability", check_gpu),
    ]

    results = []
    for name, test_fn in tests:
        try:
            result = test_fn()
            results.append(result)
        except Exception as e:
            print(f"\n❌ Test '{name}' crashed: {e}")
            results.append(False)
        print()

    print("="*60)
    print("SUMMARY")
    print("="*60)

    passed = sum(results)
    total = len(results)

    for (name, _), result in zip(tests, results):
        status = "✓" if result else "✗"
        print(f"{status} {name}")

    print(f"\n{passed}/{total} tests passed")

    if passed == total:
        print("\n🎉 All tests passed! Ready to run experiments.")
        print("\nNext steps:")
        print("  1. python main.py                    # Run simple example")
        print("  2. python examples/run_with_datasets.py --mode mixed --limit 10")
        return 0
    else:
        print("\n⚠️  Some tests failed. Fix issues before running.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
