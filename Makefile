.PHONY: up down test test-int lint format bench

up:
	docker compose up -d

down:
	docker compose down

test:
	uv run pytest tests/unit

test-int:
	uv run pytest tests/integration

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy src

format:
	uv run ruff format .
	uv run ruff check --fix .

bench:
	uv run python benchmarks/run_benchmark.py
