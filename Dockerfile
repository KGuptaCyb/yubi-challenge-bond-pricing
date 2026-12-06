# Production container for the bond pricing engine.
#   docker build -t yubi-bond-pricer . && docker run --rm yubi-bond-pricer
# The build runs the full test suite: an image is only produced if every invariant holds.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HYPOTHESIS_STORAGE_DIRECTORY=/tmp/hypothesis

WORKDIR /app

# dependencies first (layer cache); every version pinned, binary wheels only
COPY requirements.txt requirements-dev.txt ./
RUN pip install --only-binary=:all: -r requirements-dev.txt

COPY src ./src
COPY tests ./tests
COPY data/sample ./data/sample
COPY pyproject.toml ./

RUN python -m pytest -q -p no:cacheprovider

RUN useradd --create-home pricer && mkdir -p /app/out && chown pricer /app/out
USER pricer

# end to end on the sample evaluation data, then a 50k-bond benchmark
CMD ["python", "-m", "bondpricer", "run", "--out", "/app/out"]
