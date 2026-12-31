# syntax=docker/dockerfile:1
# Cross-build for i686-unknown-linux-gnu (HL server plugins are 32-bit),
# then export the raw .so via a scratch stage: `docker build -o dist .`

FROM rust:1.95-bookworm AS build

RUN dpkg --add-architecture i386 \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc-i686-linux-gnu \
        libc6-dev-i386-cross \
    && rm -rf /var/lib/apt/lists/* \
    && rustup target add i686-unknown-linux-gnu

ENV CARGO_TARGET_I686_UNKNOWN_LINUX_GNU_LINKER=i686-linux-gnu-gcc

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY src ./src

RUN cargo build --locked --release --target i686-unknown-linux-gnu

FROM scratch
COPY --from=build /src/target/i686-unknown-linux-gnu/release/libparavibe.so /paravibe.so
