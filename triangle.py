#!/usr/bin/env python3
"""Generate random points in a square then keep only those inside a right triangle.

The right triangle used is the one with vertices (0,0), (1,0), (0,1):
points satisfying x >= 0, y >= 0 and x + y <= 1.
"""
from __future__ import annotations

import argparse
import numpy as np
import matplotlib.pyplot as plt
import random


# def generate_points(n: int, seed: int | None = None) -> np.ndarray:
#     rng = np.random.default_rng(seed)
#     pts = rng.random((n, 2))
#     print(list(pts))
#     mask = pts[:, 0] + pts[:, 1] <= 1.0
#     print(list(mask))
#     return pts[mask]

def generate_points(n):
    out = []
    for i in range(n):
        x, y = random.uniform(0,1), random.uniform(0,1)
        while x + y >= 1:
            x, y = random.uniform(0,1), random.uniform(0,1)
        out.append((x,y))
    print(out)
    return np.array(out)
        

    


def plot_points(points: np.ndarray, out: str, figsize=(6, 6)) -> None:
    fig, ax = plt.subplots(figsize=figsize)
    if points.size == 0:
        ax.text(0.5, 0.5, 'No points inside triangle', ha='center', va='center')
    else:
        ax.scatter(points[:, 0], points[:, 1], s=8, color='C0')

    tri_x = [0, 1, 0, 0]
    tri_y = [0, 0, 1, 0]
    ax.plot(tri_x, tri_y, color='k')
    ax.set_aspect('equal', 'box')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title(f'{len(points)} points inside right triangle')
    plt.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description='Sample points in square and keep those in right triangle')
    parser.add_argument('--n', type=int, default=500, help='Number of random points to sample in the square')
    parser.add_argument('--out', default='triangle_sample.png', help='Output image filename')
    parser.add_argument('--seed', type=int, default=None, help='Random seed')
    args = parser.parse_args()

    points = generate_points(args.n)
    plot_points(points, args.out)
    print(f'Saved plot with {len(points)} points to {args.out}')


if __name__ == '__main__':
    main()
