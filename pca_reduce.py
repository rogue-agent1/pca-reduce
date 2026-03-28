#!/usr/bin/env python3
"""PCA dimensionality reduction from scratch."""
import sys, json, math

def mean_vec(data):
    n = len(data)
    return [sum(row[j] for row in data)/n for j in range(len(data[0]))]

def cov_matrix(data):
    mu = mean_vec(data)
    centered = [[x-m for x,m in zip(row,mu)] for row in data]
    d = len(mu); n = len(data)
    cov = [[0]*d for _ in range(d)]
    for i in range(d):
        for j in range(d):
            cov[i][j] = sum(c[i]*c[j] for c in centered)/(n-1)
    return cov, centered

def power_iteration(matrix, n_iter=200):
    n = len(matrix)
    v = [1.0/math.sqrt(n)]*n
    for _ in range(n_iter):
        mv = [sum(matrix[i][j]*v[j] for j in range(n)) for i in range(n)]
        norm = math.sqrt(sum(x*x for x in mv))
        if norm < 1e-10: break
        v = [x/norm for x in mv]
    eigenvalue = sum(v[i]*sum(matrix[i][j]*v[j] for j in range(n)) for i in range(n))
    return eigenvalue, v

def pca(data, n_components):
    cov, centered = cov_matrix(data)
    d = len(cov); components = []
    for _ in range(min(n_components, d)):
        val, vec = power_iteration(cov)
        components.append((val, vec))
        for i in range(d):
            for j in range(d):
                cov[i][j] -= val * vec[i] * vec[j]
    projected = []
    for row in centered:
        projected.append([sum(row[j]*comp[1][j] for j in range(d)) for comp in components])
    return components, projected

def main():
    if "--demo" in sys.argv:
        import random; random.seed(42)
        data = [[i + random.gauss(0,.5), i*2 + random.gauss(0,.5), random.gauss(0,3)] for i in range(20)]
        n = 2
    else:
        data = json.loads(sys.stdin.read())
        n = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    comps, proj = pca(data, n)
    total_var = sum(c[0] for c in comps)
    for i,(val,vec) in enumerate(comps):
        print(f"PC{i+1}: eigenvalue={val:.4f} ({val/total_var*100:.1f}% var)")
    print(f"\nFirst 5 projected points:")
    for p in proj[:5]:
        print(f"  {[round(x,3) for x in p]}")

if __name__ == "__main__":
    main()
