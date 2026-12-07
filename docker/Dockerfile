# Multi-Stage Production Dockerfile for singlecell-disease-atlas-harmonizer
# Combines Python 3.11 (scverse / PyTorch / scvi-tools) with R 4.3 (Harmony / Slingshot)

FROM rocker/r-ver:4.3.3 AS r-base

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    libcurl4-openssl-dev \
    libssl-dev \
    libxml2-dev \
    libgit2-dev \
    libarrow-dev \
    libgsl-dev \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Bioconductor manager, Harmony, Slingshot, tradeSeq, miloR, and arrow
RUN R -e "install.packages(c('remotes', 'optparse', 'jsonlite', 'Matrix', 'arrow', 'ggplot2'), repos='https://cloud.r-project.org')" \
    && R -e "remotes::install_bioc(c('SingleCellExperiment', 'SummarizedExperiment', 'slingshot', 'tradeSeq', 'miloR', 'edgeR', 'S4Vectors'))" \
    && R -e "remotes::install_cran('harmony')"

# Final Stage: Python 3.11 + R Runtime
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DEBIAN_FRONTEND=noninteractive \
    PATH="/usr/local/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    r-base \
    r-base-dev \
    libgomp1 \
    libcurl4 \
    libxml2 \
    libarrow-dev \
    procps \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy R site library from build stage
COPY --from=r-base /usr/local/lib/R/site-library /usr/local/lib/R/site-library

RUN useradd -m -u 1000 bioengineer
WORKDIR /workspace

COPY pyproject.toml /workspace/
RUN pip install --no-cache-dir --upgrade pip setuptools wheel hatchling \
    && pip install --no-cache-dir "torch>=2.2.0" --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir ".[app]"

COPY . /workspace/
RUN chown -R bioengineer:bioengineer /workspace

USER bioengineer

EXPOSE 8501

RUN python -c "import scanpy, torch, pydantic; print('Python Single-Cell Stack: OK')" \
    && Rscript -e "library(harmony); library(slingshot); library(tradeSeq); library(arrow); cat('R Harmony/Slingshot/tradeSeq Stack: OK\n')"

ENTRYPOINT ["atlas-harmonizer"]
CMD ["--help"]

