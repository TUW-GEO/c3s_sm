FROM mambaorg/micromamba:1.3.1-alpine
LABEL maintainer="Wolfgang Preimesberger <wolfgang.preimesberger@geo.tuwien.ac.at>"

USER root

RUN apk update && \
    apk upgrade && \
    apk add git && \
    apk add build-base && \
    apk add g++ && \
    apk add bsd-compat-headers && \
    apk add tiff

ARG MAMBA_DOCKERFILE_ACTIVATE=1

RUN micromamba install -y -n base -c conda-forge python=3.12 && \
    micromamba clean --all --yes

# The source code is only mounted for the installation (not copied into the
# image). The .git folder is needed to determine the package version.
RUN --mount=type=bind,source=.,target=/app,rw \
    git config --global --add safe.directory /app && \
    pip install --no-cache-dir /app

ENTRYPOINT ["/usr/local/bin/_entrypoint.sh"]
