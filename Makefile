.PHONY: verify
GATED = src/connections src/device.py src/image_meta.py src/preflight.py
verify:
	ruff check $(GATED) tests
	ruff format --check $(GATED) tests
	mypy
	pytest tests/test_connections_engine.py tests/test_connections_io.py \
	       tests/test_connections_cli.py tests/test_connections_rating.py \
	       tests/test_connections_arms.py \
	       tests/test_device.py tests/test_image_meta.py tests/test_preflight.py \
	       tests/test_a1_imports.py tests/test_a1_types.py tests/test_a1_cluster.py \
	       tests/test_a1_extract.py tests/test_a1_canonicalize.py \
	       tests/test_a1_bridge.py \
	       tests/test_a1_surprise.py tests/test_a1_surprise_props.py \
	       tests/test_a1_match.py tests/test_a1_diversity.py \
	       tests/test_a1_split.py tests/test_a1_cards.py \
	       tests/test_a1_freeze.py tests/test_a1_determinism.py \
	       tests/test_a1_verdict.py \
	       tests/test_windows_portability.py -q
