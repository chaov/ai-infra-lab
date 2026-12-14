"""Estimate logical KV cache storage for uniform decoder-only attention."""

import argparse


def calculate_kv_cache(
    num_layers: int,
    batch_size: int,
    seq_length: int,
    num_kv_heads: int,
    head_dim: int,
    bytes_per_element: int,
) -> int:
    """Return logical K+V storage in bytes; excludes allocator overhead."""
    values = (num_layers, batch_size, seq_length, num_kv_heads,
              head_dim, bytes_per_element)
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError("All parameters must be positive integers.")
    return (2 * num_layers * batch_size * seq_length *
            num_kv_heads * head_dim * bytes_per_element)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-layers", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--bytes-per-element", type=int, default=2)
    args = parser.parse_args()
    try:
        total = calculate_kv_cache(**vars(args))
    except ValueError as exc:
        parser.error(str(exc))
    print(f"KV Cache: {total:,} Bytes")
    print(f"KV Cache: {total / 1024**3:.3f} GiB")
    print(f"KV Cache: {total / 1000**3:.3f} GB")


if __name__ == "__main__":
    main()
