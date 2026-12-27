FROM traefik@sha256:1b619d8d1a5b81c0669c88bb131d09e8fbf578f5105e6d4bc516121ef7db0a09

RUN apk add --no-cache tzdata

RUN mkdir -p /etc/traefik/dynamic

COPY dynamic/ /etc/traefik/dynamic/
