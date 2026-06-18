.PHONY: verify
verify:
	ruff check src/connections tests
	ruff format --check src/connections tests
	mypy
	pytest tests/test_connections_engine.py tests/test_connections_io.py \
	       tests/test_connections_cli.py tests/test_connections_rating.py -q
